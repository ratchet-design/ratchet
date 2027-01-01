"""Decks of beam elements (src/thin_beam.cpp, src/thinwall.cpp): against beam theory with convergence, against the app's frame program, and beams on shells.
CalculiX is no reference here: it turns a beam into solid elements, is 7 to 15 % off in torsion, prints the stress as the mean over the section, and its
buckling factors of a frame with a corner are wrong (a square portal: 32.2, the same portal as solid elements in CalculiX itself: 53.5, here: 52.3).
References: Timoshenko and Gere, "Theory of Elastic Stability"; Argyris et al., Computer Methods in Applied Mechanics and Engineering 17/18 (1979), right-angled
frame; Southwell and Gough (1922) and Wright et al., Journal of Applied Mechanics 49 (1982), rotating beam; Cowper (1966), shear factors."""
import glob, json, math, os, subprocess, sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_shell_decks as shells

fast, mises, decks = shells.fast, shells.mises, shells.decks
E, NU, RHO, L = 2e5, 0.3, 7.85e-9, 200.0
G = E / 2 / (1 + NU)
SECTIONS = {  # name: (SECTION, sizes, area, I about direction 1, I about direction 2, half depth along direction 1 and 2, torsion constant, torsion modulus)
    "rect": ("RECT", "10, 20", 200, 10 * 20 ** 3 / 12, 20 * 10 ** 3 / 12, 5, 10, 0.2287 * 20 * 10 ** 3, 0.2459 * 20 * 10 ** 2),
    "round": ("CIRC", "20, 20", math.pi * 100, math.pi * 2500, math.pi * 2500, 10, 10, math.pi * 5000, math.pi * 500),
    "tube": ("PIPE", "10, 2", math.pi * 36, math.pi * (1e4 - 4096) / 4, math.pi * (1e4 - 4096) / 4, 10, 10, math.pi * (1e4 - 4096) / 2, math.pi * (1e4 - 4096) / 20),
    "box": ("BOX", "20, 30, 2, 2, 2, 2", 184, (20 * 30 ** 3 - 16 * 26 ** 3) / 12, (30 * 20 ** 3 - 26 * 16 ** 3) / 12, 10, 15, None, None),
}


def beam(sec="rect", n=2, kind="B31", to=(L, 0, 0), up=(0, 1, 0), offset="", start=1, elset="EALL"):  # a straight line of n elements: its cards up to the section
    s, sizes = SECTIONS[sec][:2] if sec in SECTIONS else sec; mid = kind.startswith("B32"); q = 2 * n if mid else n; to = np.array(to, float)
    t = f"*NODE, NSET=NALL\n" + "".join(f"{start + i}, " + ", ".join(f"{v:.16g}" for v in to * i / q) + "\n" for i in range(q + 1)) + f"*ELEMENT, TYPE={kind}, ELSET={elset}\n"
    t += "".join(f"{start + e}, " + ", ".join(str(start + v) for v in ((2 * e, 2 * e + 1, 2 * e + 2) if mid else (e, e + 1))) + "\n" for e in range(n))
    return t + f"*BEAM SECTION, ELSET={elset}, MATERIAL=MAT, SECTION={s}{offset}\n{sizes}\n" + ", ".join(f"{v:.16g}" for v in up) + "\n"


MAT = f"*MATERIAL, NAME=MAT\n*ELASTIC\n{E}, {NU}\n*DENSITY\n{RHO}\n"
OUT = "*NODE FILE\nU, RF\n*EL FILE\nS\n*END STEP\n"
static = lambda load: "*STEP\n*STATIC\n" + load + OUT
modes = lambda n=6: f"*STEP\n*FREQUENCY\n{n}\n*NODE FILE\nU\n*END STEP\n"
buckle = lambda load, n=4: f"*STEP\n*BUCKLE\n{n}\n{load}*NODE FILE\nU\n*END STEP\n"
held = lambda rows: "*BOUNDARY\n" + "".join(f"{r}\n" for r in rows)


def solve(d, text, analysis="static"):  # static: ({node: displacement}, {node: stress}, {node: reaction}); else the summary of the run
    open(os.path.join(d, "job.inp"), "w").write(text); rc, why, info, r = fast(d, analysis); assert rc == 0, why
    return info if analysis != "static" else tuple(r[f, 1, 0] for f in ("displacement", "stress", "reactions"))


vm = lambda s: float(mises(np.array(list(s.values()))).max())
along = lambda s: float(abs(np.array(list(s.values()))[:, 0]).max())  # the stress along a beam that lies in x
near = lambda got, want, tol: abs(got / want - 1) <= tol or print("got", got, "want", want)


# ---- one beam against beam theory ----

@pytest.mark.parametrize("sec", SECTIONS)
@pytest.mark.parametrize("kind", ["B31", "B32", "B33"])
def test_cantilever(sec, kind, tmp_path):
    """Two elements are exact: tip force along both directions of the section, pull, torque, even load, own weight. B31 and B32 deform in shear, B33 does not.
    The reaction is without the share of an even load that acts on the held node itself, as in CalculiX."""
    _, _, A, I1, I2, c1, c2, J, W = SECTIONS[sec]; base = MAT + beam(sec, kind=kind) + held(["1, 1, 6"]); tip = 5 if kind == "B32" else 3; on = lambda k, v: static(f"*CLOAD\n{tip}, {k}, {v}\n"); F, l = 100.0, L / (4 if kind == "B32" else 2)
    shear = {"rect": (12 + 11 * NU) / 10 / (1 + NU), "round": (7 + 6 * NU) / 6 / (1 + NU)}.get(sec) if kind != "B33" else 0
    for k, I, c in ((3, I1, c2), (2, I2, c1)):  # direction 1 is y, direction 2 is z
        u, s, r = solve(tmp_path, base + on(k, -F)); w = F * L ** 3 / 3 / E / I
        if shear is not None: assert near(-u[tip][k - 1], w + shear * F * L / G / A, 1e-9)
        assert near(along(s), F * L * c / I, 1e-6) and near(vm(s), F * L * c / I, 0.025 if sec == "box" else 1e-3) and near(r[1][k - 1], F, 1e-9)
    u, s, r = solve(tmp_path, base + on(1, F)); assert near(u[tip][0], F * L / E / A, 1e-9) and near(vm(s), F / A, 1e-6)
    if W: u, s, r = solve(tmp_path, base + on(4, 1e4)); assert near(vm(s) / 3 ** 0.5, 1e4 / W, 5e-4)
    for load, k, q, I, c in (("P2, -2", 3, 2 * 2 * c1, I1, c2), ("P1, -2", 2, 2 * 2 * c2, I2, c1), ("GRAV, 1e7, 0, 0, -1", 3, RHO * A * 1e7, I1, c2)):
        u, s, r = solve(tmp_path, base + static(f"*DLOAD\nEALL, {load}\n"))
        if shear is not None: assert near(-u[tip][k - 1], q * L ** 4 / 8 / E / I + shear * q * L ** 2 / 2 / G / A, 1e-9)
        assert near(along(s), q * L * L / 2 * c / I, 1e-6) and near(vm(s), q * L * L / 2 * c / I, 0.025 if sec == "box" else 1e-3) and near(r[1][k - 1], q * (L - l / 2), 1e-9)
    u, s, r = solve(tmp_path, base + static("*DLOAD\nEALL, CENTRIF, 1e6, 0, 0, 0, 0, 0, 1\n")); assert near(u[tip][0], RHO * 1e6 * L ** 3 / 3 / E, 1e-9) and near(r[1][0], -RHO * A * 1e6 * (L * L / 2 - l * l / 6), 1e-9)


def test_frequencies(tmp_path):
    """A slender cantilever, bending both ways: beam theory with convergence, stress and effective mass of its first mode; and a free beam has six rigid motions."""
    b = {}
    for kind in ("B33", "B31"):
        for n in (4, 8, 16):
            f = np.array(solve(tmp_path, MAT + beam(n=n, kind=kind, to=(400, 0, 0)) + held(["1, 1, 6"]) + modes(), "modal")["freq_hz"]); b[kind, n] = f
    lam = np.array([1.875104, 4.694091]) ** 2; want = sorted(l / 2 / math.pi / 400 ** 2 * math.sqrt(E * I / RHO / 200) for l in lam for I in SECTIONS["rect"][3:5]); print({k: v.round(2).tolist() for k, v in b.items()}, want)
    assert abs(b["B33", 16][:4] / want - 1).max() < 5e-3 and all(abs(b[k, 8][:4] / b[k, 16][:4] - 1).max() < 0.01 for k in ("B31", "B33"))
    open(tmp_path / "job.inp", "w").write(MAT + beam(n=16, kind="B33", to=(400, 0, 0)) + held(["1, 1, 6"]) + modes()); json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "analysis": "modal", "must": ["eigenvalues", "mode_shape", "stress", "effective_mass"], "want": [], "threads": 4}, open(tmp_path / "job.json", "w"))
    subprocess.run([shells.FAST, "--job", "job.json", "--json", "out.json"], cwd=tmp_path, check=True, capture_output=True); q = decks.read_res(str(tmp_path / "job.res")); info = json.load(open(tmp_path / "out.json")); shape, s = q["mode_shape", 1, 1], q["stress", 1, 1]
    assert near(along(s), E * 5 * (1.875104 / 400) ** 2 * abs(shape[17][1]), 2e-3) and near(np.array(info["effective_mass"])[0][1], 0.6131 * RHO * 200 * 400, 2e-3)
    f = solve(tmp_path, MAT + beam(n=6) + modes(8), "modal")["freq_hz"]; assert max(abs(v) for v in f[:6]) < 1e-2 * f[6]


# ---- buckling ----

def corner(n, load, held_rows):  # Argyris: two legs of 240, a strip of 0.6 x 30 lying in the plane of the frame
    m = 2 * n + 1; x = [(240 * i / n, 0) for i in range(n + 1)] + [(240, -240 * i / n) for i in range(1, n + 1)]
    return "*NODE\n" + "".join(f"{i + 1}, {p:.16g}, {q:.16g}, 0\n" for i, (p, q) in enumerate(x)) + "*ELEMENT, TYPE=B33, ELSET=EALL\n" + "".join(f"{i + 1}, {i + 1}, {i + 2}\n" for i in range(2 * n)) + "*MATERIAL, NAME=MAT\n*ELASTIC\n71240, 0.31\n*BEAM SECTION, ELSET=EALL, MATERIAL=MAT, SECTION=RECT\n0.6, 30\n0, 0, 1\n" + held_rows.replace("%m", str(m)) + buckle(load.replace("%m", str(m)))


def portal(bar, n=8):  # columns and beam of 1000, a side force of 300 at one corner
    x = [(0, 1000 * i / n) for i in range(n + 1)] + [(1000 * i / n, 1000) for i in range(1, n + 1)] + [(1000, 1000 - 1000 * i / n) for i in range(1, n + 1)]; m = 3 * n + 1
    return "*NODE\n" + "".join(f"{i + 1}, {p:.16g}, 0, {q:.16g}\n" for i, (p, q) in enumerate(x)) + "*ELEMENT, TYPE=B33, ELSET=EALL\n" + "".join(f"{i + 1}, {i + 1}, {i + 2}\n" for i in range(3 * n)) + f"*MATERIAL, NAME=MAT\n*ELASTIC\n205000, 0.29\n*BEAM SECTION, ELSET=EALL, MATERIAL=MAT, SECTION=RECT\n{bar}, {bar}\n0, 1, 0\n" + held(["1, 1, 6", f"{m}, 1, 6"]) + buckle(f"*CLOAD\n{n + 1}, 1, 300\n")


I1, I2, J = SECTIONS["rect"][3], SECTIONS["rect"][4], SECTIONS["rect"][7]
column = lambda n: MAT + beam(n=n, kind="B33", to=(400, 0, 0)) + held(["1, 1, 6"]) + buckle(f"*CLOAD\n{n + 1}, 1, -1\n")
sideways = lambda n: MAT + beam("strip", n=n, kind="B33", to=(400, 0, 0)) + held(["1, 1, 6"]) + buckle(f"*CLOAD\n{n + 1}, 3, -1\n")
SECTIONS["strip"] = ("RECT", "2, 40", 80, 2 * 40 ** 3 / 12, 40 * 8 / 12, 1, 20, None, None)
STRIP = math.sqrt(E * 40 * 8 / 12 * G * 40 * 8 / 3 * (1 - 0.63 * 2 / 40))  # sqrt(E I G J)
ELASTIC = {  # name: (n -> deck, theory, {elements: largest error})
    "column": (column, math.pi ** 2 * E * I2 / 4 / 400 ** 2, {2: 1e-3, 4: 1e-4}),
    "strip on edge": (sideways, 4.0126 * STRIP / 400 ** 2, {4: 0.03, 16: 0.004}),
    "corner, force": (lambda n: corner(n, "*CLOAD\n%m, 1, 1\n", held(["1, 1, 6"])), 1.088, {4: 0.005, 10: 0.005, 20: 0.005}),
    "corner, moments": (lambda n: corner(n, "*CLOAD\n1, 6, 1\n%m, 6, -1\n", "*EQUATION\n2\n%m, 1, 1, %m, 2, 1\n" + held(["1, 1, 5", "%m, 3, 5"])), 622.2, {4: 0.03, 10: 0.006, 20: 0.006}),
    "portal": (lambda n: portal(20, n=n), 53.49, {4: 0.03, 16: 0.03}),  # 53.49: the portal of solid elements, 4416 C3D10, with the feet clamped over their whole face
}


@pytest.mark.parametrize("name", ELASTIC)
def test_buckling(name, tmp_path):
    fn, want, tol = ELASTIC[name]; got = {n: next(f for f in solve(tmp_path, fn(n), "buckle")["buckling_factors"] if f > 0) for n in tol}; print(name, got, want)
    assert all(abs(got[n] / want - 1) <= t for n, t in tol.items()), (got, want)


@pytest.mark.parametrize("part", [0.5, -0.5], ids=["pushed", "pulled"])
def test_buckling_after_preload(part, tmp_path):
    """A column that already carries half its buckling load P (or is pulled with as much) has 0.5 P (1.5 P) left."""
    text = column(8); f = lambda t: next(f for f in solve(tmp_path, t, "buckle")["buckling_factors"] if f > 0); P = f(text); at = text.index("*STEP\n*BUCKLE")
    left = f(text[:at] + static(f"*CLOAD\n9, 1, {-part * P:.12g}\n") + text[at:].replace("*STEP\n*BUCKLE", "*STEP, PERTURBATION\n*BUCKLE")); print(P, left); assert near(left, (1 - part) * P, 1e-3)


def test_pressure_that_turns(tmp_path):
    """A quarter of a ring under pressure from outside: 3 EI / R^3, also with a part of it before the step. And a T that is pressed on its free crossbar: the Euler load of its post, as the load keeps its direction there."""
    a = [math.pi / 2 * i / 24 for i in range(25)]; line = lambda pts, el: "*NODE\n" + "".join(f"{i + 1}, {p:.16g}, {q:.16g}, 0\n" for i, (p, q) in enumerate(pts)) + "*ELEMENT, TYPE=B33, ELSET=EALL\n" + "".join(f"{i + 1}, {p}, {q}\n" for i, (p, q) in enumerate(el)) + "*BEAM SECTION, ELSET=EALL, MATERIAL=MAT, SECTION=RECT\n1, 1\n0, 0, 1\n"
    first = lambda t: next((f for f in solve(tmp_path, t, "buckle")["buckling_factors"] if f > 0), 1e9); two = lambda s, p, q: static(p) + buckle(q, 2).replace("*STEP", "*STEP, PERTURBATION")
    ring = MAT + line([(100 * math.cos(v), 100 * math.sin(v)) for v in a], [(i + 1, i + 2) for i in range(24)]) + held([f"{i + 1}, 3, 5" for i in range(25)] + ["1, 2, 2", "1, 6, 6", "25, 1, 1", "25, 6, 6"]); want = 3 * E / 12 / 100 ** 3
    got = {s: first(ring + buckle(f"*DLOAD\nEALL, P2, {s * 0.01}\n", 2)) * 0.01 for s in (1, -1)}; s = min(got, key=got.get); before = first(ring + two(s, f"*DLOAD\nEALL, P2, {s * 0.02}\n", f"*DLOAD\nEALL, P2, {s * 0.01}\n")) * 0.01
    n = 8; tee = MAT + line([(0, 200 * i / n) for i in range(n + 1)] + [(-5, 200), (5, 200)], [(i + 1, i + 2) for i in range(n)] + [(n + 2, n + 1), (n + 1, n + 3)]) + held(["1, 1, 6"] + [f"{i + 1}, 3, 5" for i in range(n + 3)]) + f"*ELSET, ELSET=TOP\n{n + 1}, {n + 2}\n"; euler = math.pi ** 2 * E / 12 / 4 / 200 ** 2 / 10
    tops = {q: first(tee + buckle(f"*DLOAD\nTOP, P2, {q}\n", 2)) for q in (0.1, -0.1)}; q = min(tops, key=tops.get); half = first(tee + two(q, f"*DLOAD\nTOP, P2, {q / 0.1 * euler / 2}\n", f"*DLOAD\nTOP, P2, {q}\n")) * 0.1; print(got, want, before, tops, euler, half)
    assert near(got[s], want, 0.01) and near(before + 0.02, want, 0.01) and near(tops[q] * 0.1, euler, 0.005) and near(half, euler / 2, 0.01)


def test_pressure_on_a_wall_bent_by_the_preload(tmp_path):
    """A cantilever that a moment bends before the step feels the growing pressure on the bent wall: the factors of a beam made with that shape."""
    k, n, got = 0.002, 24, []
    for bent in (1, 0):
        x = [100 * i / n for i in range(n + 1)]; text = MAT + "*NODE, NSET=NALL\n" + "".join(f"{i + 1}, {v:.16g}, {k * v * v / 2 * bent:.16g}, 0\n" for i, v in enumerate(x)) + "*ELEMENT, TYPE=B33, ELSET=EALL\n" + "".join(f"{i + 1}, {i + 1}, {i + 2}\n" for i in range(n)) + "*BEAM SECTION, ELSET=EALL, MATERIAL=MAT, SECTION=RECT\n1, 1\n0, 0, 1\n" + held(["1, 1, 6"] + [f"{i + 2}, 3, 5" for i in range(n)])
        grow = buckle("*DLOAD\nEALL, P2, 0.1\n", 4); f = solve(tmp_path, text + (grow if bent else static(f"*CLOAD\n{n + 1}, 6, {k * E / 12:.12g}\n") + grow.replace("*STEP", "*STEP, PERTURBATION")), "buckle")["buckling_factors"]; print(bent, f); got.append((min(v for v in f if v > 0), max(v for v in f if v < 0)))
    assert all(near(got[1][i], got[0][i], 0.05) for i in (0, 1)), got


# ---- supports, couplings, loads that turn, preload ----

def test_couplings(tmp_path):
    """A prescribed turn, an offset, springs, a skew hinge, a coupling, a rigid plate over two beams."""
    P = 100.0; S = lambda t: solve(tmp_path, MAT + t); EI = E * I1
    u, s, r = S(beam(n=4, kind="B33") + held(["1, 1, 6", "5, 1, 6"]) + static("*BOUNDARY\n1, 5, 5, 0.01\n")); assert near(-u[3][2], 0.01 * L / 8, 1e-9) and near(vm(s), 4 * E * 0.01 * 10 / L, 1e-3) and near(r[1][2], -r[5][2], 1e-9)
    u, s, _ = S(beam(offset=", OFFSET2=0.5") + held(["1, 1, 6"]) + static(f"*CLOAD\n3, 1, {P}\n")); assert near(abs(u[3][2]), P * 10 * L * L / 2 / EI, 1e-9) and near(vm(s), P / 200 + P * 10 * 10 / I1, 1e-6)
    u, s, _ = S(beam(kind="B33") + "*ELEMENT, TYPE=SPRING1, ELSET=K\n90, 3\n*SPRING, ELSET=K\n3\n50.0\n" + held(["1, 1, 6"]) + static(f"*CLOAD\n3, 3, {P}\n")); assert near(u[3][2], P / (3 * EI / L ** 3 + 50), 1e-9)
    a = np.radians(30); c, q = np.cos(a), np.sin(a)  # the same beam lying at 30 degrees, on a hinge about its own direction 1 and a skew roller
    u0, s0, _ = S(beam(n=2) + held(["1, 1, 4", "1, 6, 6", "3, 2, 4"]) + static(f"*CLOAD\n2, 3, {-P}\n3, 1, {P}\n"))
    u1, s1, _ = S(beam(n=2, to=(L * c, L * q, 0), up=(-q, c, 0)) + f"*NSET, NSET=N, GENERATE\n1, 3, 1\n*TRANSFORM, NSET=N, TYPE=R\n{c}, {q}, 0, {-q}, {c}, 0\n" + held(["1, 1, 4", "1, 6, 6", "3, 2, 4"]) + static(f"*CLOAD\n2, 3, {-P}\n3, 1, {P}\n"))
    assert near(-u0[2][2], P * L ** 3 / 48 / EI + (12 + 11 * NU) / 10 / (1 + NU) * P * L / 4 / G / 200, 1e-9) and near(u1[2][2], u0[2][2], 1e-9) and near(vm(s1), vm(s0), 1e-6) and near(u1[3][0] / c, u0[3][0], 1e-9)
    two = beam(kind="B33", to=(L, 0, 0)) + beam(kind="B33", start=11, elset="E2").replace(", 0, 0\n", ", 60, 0\n") + "*NODE\n20, 200, 30, 0\n21, 200, 30, 0\n*NSET, NSET=TIP\n3, 13\n*RIGID BODY, NSET=TIP, REF NODE=20, ROT NODE=21\n" + held(["1, 1, 6", "11, 1, 6"])
    K = 2 * np.array([[12 * E * I2 / L ** 3, -6 * E * I2 / L ** 2], [-6 * E * I2 / L ** 2, 4 * E * I2 / L + E * 200 / L * 900]]); w, t = np.linalg.solve(K, [P, 0]); u, _, _ = S(two + static(f"*CLOAD\n20, 2, {P}\n")); assert near(u[3][1], w, 1e-9) and near(u[3][0], 30 * t, 1e-6), (u[3], w, t)
    w, t = np.linalg.solve(K, [0, 1e4]); u, _, _ = S(two + static("*CLOAD\n21, 3, 1e4\n")); assert near(u[3][0], 30 * t, 1e-9)


def test_reaction_of_a_rigid_root(tmp_path):
    """Two beams on a rigid root that its reference and rotation node hold: they carry the loads and their moments about the reference node; it was 0."""
    P = 100.0; two = beam(kind="B33", to=(L, 0, 0)) + beam(kind="B33", start=11, elset="E2").replace(", 0, 0\n", ", 60, 0\n") + "*NODE\n20, 0, 30, 0\n21, 0, 30, 0\n*NSET, NSET=ROOT\n1, 11\n*RIGID BODY, NSET=ROOT, REF NODE=20, ROT NODE=21\n"
    _, _, r = solve(tmp_path, MAT + two + held(["20, 1, 3", "21, 1, 3"]) + static(f"*CLOAD\n3, 2, {P}\n13, 3, {P}\n")); print(r[20], r[21])
    assert abs(r[20] + [0, P, P]).max() < 1e-6 * P and abs(r[21] + [30 * P, -L * P, L * P]).max() < 1e-6 * L * P


def test_modes_after_preload(tmp_path):
    """A pushed and a pulled beam on two hinges: f^2 falls and grows with P over the Euler load (and with the length, which the preload changes, as in CalculiX); a spinning cantilever: the two bending planes differ by the speed squared."""
    n, Q = 12, math.pi ** 2 * E * I2 / 400 ** 2; base = MAT + beam(n=n, kind="B33", to=(400, 0, 0)) + held(["1, 1, 4", f"{n + 1}, 2, 3"]); after = "*STEP, PERTURBATION\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
    f = lambda t: np.array(solve(tmp_path, t, "modal")["freq_hz"]); f0 = f(base + modes())[0]; assert near(f0, math.pi / 2 / 400 ** 2 * math.sqrt(E * I2 / RHO / 200), 1e-3)
    for p in (-0.6, 0.8): assert near((f(base + static(f"*CLOAD\n{n + 1}, 1, {p * Q}\n") + after)[0] / f0) ** 2, 1 + p * (1 - 3 * Q / E / 200), 1e-5)
    rod = MAT + beam("round", n=16, kind="B33", to=(1000, 0, 0)) + held(["1, 1, 6"]); unit = math.sqrt(E * math.pi * 2500 / RHO / math.pi / 100) / 1000 ** 2
    for speed, want in ((2, 4.1373), (10, 11.2023)):  # Wright et al., table for a hub of radius 0
        W2 = (speed * unit) ** 2; g = f(rod + static(f"*DLOAD\nEALL, CENTRIF, {W2:.12g}, 0, 0, 0, 0, 0, 1\n") + after)[:2] * 2 * math.pi; assert near(g[1] / unit, want, 2e-3) and near((g[1] ** 2 - g[0] ** 2) / W2, 1, 1e-3)


def test_stress_of_modes_after_preload(tmp_path):
    """A beam on two hinges, one of them free to slide, bent by a load across and pulled: its first mode still bends it like a sine, sigma = E z w'', without a force along it."""
    n, k = 16, math.pi / 400; text = MAT + beam(n=n, kind="B33", to=(400, 0, 0)) + held(["1, 1, 4", f"{n + 1}, 2, 3"])
    text += static(f"*CLOAD\n{n // 2 + 1}, 2, -200\n{n + 1}, 1, 3000\n") + "*STEP, PERTURBATION\n*FREQUENCY\n2\n*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    open(tmp_path / "job.inp", "w").write(text); rc, why, _, r = fast(tmp_path, "modal"); assert rc == 0, why
    u, s = r["mode_shape", 2, 1], r["stress", 2, 1]; w = np.array([u[i + 1][1] for i in range(n + 1)]); got = np.array([abs(s[i + 1][0]) for i in range(n + 1)]); want = E * 5 * k * k * abs(w); print(got / want.max(), want / want.max())
    assert abs(got - want).max() < 0.01 * want.max()


# ---- beams and shells in one model ----

def strip(n, m, wide, long, t, nu):  # a plate strip along x from net(), its nodes on the middle line in order, and the cards
    x, el, uv = shells.net(n, m, lambda u, v: (u * long, (v - 0.5) * wide, 0)); mid = [int(i) + 1 for i in np.where(abs(x[:, 1]) < 1e-9)[0]]
    return x, mid, "*NODE, NSET=NALL\n" + "".join(f"{i + 1}, {a:.16g}, {b:.16g}, {c:.16g}\n" for i, (a, b, c) in enumerate(x)) + "*ELEMENT, TYPE=S6, ELSET=PLATE\n" + "".join(f"{k + 1}, " + ", ".join(str(i + 1) for i in c) + "\n" for k, c in enumerate(el)) + f"*MATERIAL, NAME=MAT\n*ELASTIC\n{E}, {nu}\n*DENSITY\n{RHO}\n*SHELL SECTION, ELSET=PLATE, MATERIAL=MAT\n{t}\n"


def test_stiffener(tmp_path):
    """A plate strip with a rib under it, built in at one end, without Poisson's ratio: the T-section of beam theory."""
    t, h, b, wide, long = 2.0, 16.0, 4.0, 20.0, 400.0; x, mid, cards = strip(20, 2, wide, long, t, 0.0); e = (t + h) / 2; A = np.array([wide * t, b * h]); z0 = A[1] * -e / A.sum(); I = wide * t ** 3 / 12 + b * h ** 3 / 12 + A[0] * z0 ** 2 + A[1] * (-e - z0) ** 2
    rib = "*ELEMENT, TYPE=B32, ELSET=RIB\n" + "".join(f"{5001 + k}, {mid[2 * k]}, {mid[2 * k + 1]}, {mid[2 * k + 2]}\n" for k in range(len(mid) // 2)) + f"*BEAM SECTION, ELSET=RIB, MATERIAL=MAT, SECTION=RECT, OFFSET2={e / h}\n{b}, {h}\n0, 1, 0\n"
    root = [int(i) + 1 for i in np.where(x[:, 0] < 1e-9)[0]]; u, s, r = solve(tmp_path, cards + rib + held([f"{i}, 1, 6" for i in root]) + static(f"*CLOAD\n{mid[-1]}, 3, -10\n"))
    w = 10 * long ** 3 / 3 / E / I; print(u[mid[-1]][2], w); assert near(-u[mid[-1]][2], w, 0.01) and near(sum(r[i][2] for i in root), 10, 1e-6)
    f = solve(tmp_path, cards + rib + held([f"{i}, 1, 6" for i in root]) + modes(), "modal")["freq_hz"]; w = 3.51602 / 2 / math.pi / long ** 2 * math.sqrt(E * I / RHO / A.sum()); print(f, w); assert min(abs(v / w - 1) for v in f) < 0.01


def test_strip_goes_on_as_beam(tmp_path):
    """A cantilever, its first half a plate strip and its second half a beam of the same section, joined by a stiff cross beam on the edge: one beam of the full length."""
    x, mid, cards = strip(12, 2, 20.0, 200.0, 2.0, 0.0); c = mid[-1]; edge, root = ([i + 1 for i in range(len(x)) if abs(x[i, 0] - at) < 1e-9] for at in (200, 0)); n, I = 8, 20 * 8 / 12
    deck = cards + "*NODE\n" + "".join(f"{9001 + i}, {200 + 200 * (i + 1) / n:.16g}, 0, 0\n" for i in range(n)) + "*ELEMENT, TYPE=B33, ELSET=BAR\n" + "".join(f"{9001 + i}, {c if i == 0 else 9000 + i}, {9001 + i}\n" for i in range(n))
    deck += "*BEAM SECTION, ELSET=BAR, MATERIAL=MAT, SECTION=RECT\n2, 20\n0, 0, 1\n*ELEMENT, TYPE=B33, ELSET=CROSS\n" + "".join(f"{9100 + k}, {a}, {b}\n" for k, (a, b) in enumerate(zip(edge, edge[1:]))) + "*MATERIAL, NAME=STIFF\n*ELASTIC\n2e8, 0\n*DENSITY\n1e-15\n*BEAM SECTION, ELSET=CROSS, MATERIAL=STIFF, SECTION=RECT\n8, 8\n0, 0, 1\n" + held([f"{i}, 1, 6" for i in root]); tip = 9000 + n
    u, s, _ = solve(tmp_path, deck + static(f"*CLOAD\n{tip}, 3, -0.1\n")); f = solve(tmp_path, deck + modes(), "modal")["freq_hz"]; b = solve(tmp_path, deck + buckle(f"*CLOAD\n{tip}, 1, -1\n"), "buckle")["buckling_factors"]
    print(u[tip][2], f, b); assert near(-u[tip][2], 0.1 * 400 ** 3 / 3 / E / I, 0.005) and near(f[0], 3.51602 / 2 / math.pi / 400 ** 2 * math.sqrt(E * I / RHO / 40), 0.005) and near(min(v for v in b if v > 0), math.pi ** 2 * E * I / 4 / 400 ** 2, 0.005)


def test_post_on_plate(tmp_path):
    """A post stands on the middle of a plate: a torque about the normal of the plate goes through it as shear T / (2 pi r^2 t), a side force as bending."""
    x, mid, cards = strip(24, 24, 200.0, 200.0, 2.0, NU); c = mid[len(mid) // 2]; edge = [i + 1 for i in range(len(x)) if min(x[i, 0], 200 - x[i, 0], 100 - abs(x[i, 1])) < 1e-9]
    post = "*NODE\n9001, 100, 0, 25\n9002, 100, 0, 50\n*ELEMENT, TYPE=B31, ELSET=POST\n" + f"9001, {c}, 9001\n9002, 9001, 9002\n*BEAM SECTION, ELSET=POST, MATERIAL=MAT, SECTION=CIRC\n12, 12\n0, 1, 0\n"
    base = cards + post + held([f"{i}, 1, 6" for i in edge]); T = 1e4; u, s, r = solve(tmp_path, base + static(f"*CLOAD\n9002, 6, {T}\n"))
    ring = [i + 1 for i in range(len(x)) if 45 < math.hypot(x[i, 0] - 100, x[i, 1]) < 55]; tau = np.mean([mises(s[i][None])[0] / 3 ** 0.5 * (math.hypot(x[i - 1, 0] - 100, x[i - 1, 1])) ** 2 for i in ring]); print("shear", tau, T / 2 / math.pi / 2)
    assert near(tau, T / 2 / math.pi / 2, 0.02) and max(abs(v[2]) for v in u.values()) < 1e-9
    u, s, r = solve(tmp_path, base + static("*CLOAD\n9002, 1, 10\n")); assert near(-sum(r[i][0] for i in edge), 10, 1e-6)


# ---- the frames of the app: its own frame program solves the same setup.json ----

FRAMES = sorted(glob.glob(os.path.join(decks.APP, "parts", "frame-*", "setup.json")) + glob.glob(os.path.join(decks.APP, "tests", "reference", "frame-*", "setup.json")))
CUT = {"tube": lambda d: ("PIPE", (d["od_mm"] / 2, d["wall_mm"])), "circ": lambda d: ("CIRC", (d["d_mm"],) * 2), "rect": lambda d: ("RECT", (d["h_mm"], d["w_mm"])), "box": lambda d: ("BOX", (d["h_mm"], d["w_mm"]) + (d["wall_mm"],) * 4)}


def frame_deck(st, step, n=4, kind="B33"):  # deck up to the output cards (a step without its first card), and the nodes of every member
    fr, m = st["frame"], st["material"]; ids = {k: i + 1 for i, k in enumerate(fr["nodes"])}; X = {ids[k]: np.array(v, float) for k, v in fr["nodes"].items()}; body, ties, lines, used, e = "", "", [], set(), 0
    def new(x): X[len(X) + 1] = x; return len(X)
    for k, mb in enumerate(fr["members"]):
        a, b = X[ids[mb["a"]]], X[ids[mb["b"]]]; ex = (b - a) / np.linalg.norm(b - a); up = np.array(mb.get("up", [0, 0, 1] if abs(ex[2]) < 0.99 else [0, 1, 0]), float); up -= up @ ex * ex; ends = []
        for name, pin in ((mb["a"], mb.get("pin_a")), (mb["b"], mb.get("pin_b"))):  # a pin: a second node that moves along and turns along about the member only
            i = ids[name]
            if pin and i in used:
                q = new(X[i]); ties += "".join(f"*EQUATION\n2\n{q}, {d}, 1, {i}, {d}, -1\n" for d in (1, 2, 3)); on = sorted((d for d in range(3) if abs(ex[d]) > 1e-12), key=lambda d: -abs(ex[d]))
                ties += f"*EQUATION\n{2 * len(on)}\n" + "".join(f"{w}, {d + 4}, {s * ex[d]:.16g}\n" for w, s in ((q, 1), (i, -1)) for d in on); i = q
            used.add(i); ends.append(i)
        line = [ends[0]] + [new(a + (b - a) * j / n) for j in range(1, n)] + [ends[1]]; lines.append(line); word, sizes = CUT[(s := next(iter(fr["sections"][mb["section"]].items())))[0]](s[1])
        body += f"*ELEMENT, TYPE={kind}, ELSET=M{k}\n" + "".join(f"{e + j + 1}, {line[j]}, {line[j + 1]}\n" for j in range(n)) + f"*BEAM SECTION, ELSET=M{k}, MATERIAL=MAT, SECTION={word}\n" + ", ".join(map(str, sizes)) + "\n" + ", ".join(f"{v:.16g}" for v in up) + "\n"; e += n
    load = "".join(f"{ids[l['node']]}, {i + 1}, {v}\n" for l in (fr.get("steps") or [{"loads": fr.get("loads", [])}])[step]["loads"] for i, v in enumerate(l.get("force", [0] * 3) + l.get("moment", [0] * 3)) if v); g = np.array(fr.get("gravity", [0, 0, 0]), float)
    return "*NODE\n" + "".join(f"{i}, " + ", ".join(f"{v:.16g}" for v in x) + "\n" for i, x in X.items()) + body + "*ELSET, ELSET=EALL\n" + "".join(f"M{k}\n" for k in range(len(lines))) + f"*MATERIAL, NAME=MAT\n*ELASTIC\n{m['E_MPa']}, {m['nu']}\n*DENSITY\n{m.get('density_t_mm3', 1e-9)}\n" + ties + held([f"{ids[s['node']]}, {d}" for s in fr["supports"] for d in s["dofs"]]), ("*CLOAD\n" + load if load else "") + (f"*DLOAD\nEALL, GRAV, {np.linalg.norm(g):.16g}, " + ", ".join(f"{v:.16g}" for v in g / np.linalg.norm(g)) + "\n" if g.any() else ""), lines


@pytest.fixture(scope="module")
def program():
    sys.path.insert(0, decks.APP); import frame; return frame


@pytest.mark.parametrize("path", FRAMES, ids=[os.path.basename(os.path.dirname(p)) for p in FRAMES])
def test_frames_of_the_app(path, program, tmp_path):
    """Displacement at every named node and the peak stress of every member; the lowest buckling factor of every step."""
    st = json.load(open(path)); M, err = program.parse(st); assert not err
    if "mechanism" in path:
        head, load, _ = frame_deck(st, 0); open(tmp_path / "job.inp", "w").write(head + static(load)); rc, why, _, _ = fast(tmp_path); assert rc and "free to move" in why; return
    _, U, res = program.analyse(M); N = len(M["nm"])
    for k, (name, _) in enumerate(M["steps"]):
        head, load, lines = frame_deck(st, k); u, s, _ = solve(tmp_path, head + static(load)); want = U[:, k].reshape(-1, 6)[:, :3]
        assert abs(np.array([u[i + 1] for i in range(N)]) - want[:N]).max() <= 1e-6 * max(abs(want).max(), 1e-6)
        for line, m in zip(lines, res["members"]): v = m["steps"][name]["vm_MPa"]; assert abs(vm({i: s[i] for i in line}) - v) <= 1e-5 * max(v, 1)
        f = min((f for f in solve(tmp_path, head + buckle(load, 6), "buckle")["buckling_factors"] if f > 0), default=None); print(name, f, res["bk"][name]); assert near(f, res["bk"][name], 1e-3)


# ---- what is refused, in one sentence ----

NO = {  # name: (word of the reason, deck)
    "truss": ("T3D2", lambda: MAT + beam(kind="T3D2") + held(["1, 1, 6"]) + static("*CLOAD\n3, 3, 1\n")),
    "section": ("SECTION", lambda: MAT + beam(("GENERAL", "1, 1, 1, 1, 1")) + held(["1, 1, 6"]) + static("*CLOAD\n3, 3, 1\n")),
    "walls": ("wall", lambda: MAT + beam(("BOX", "20, 30, 2, 2, 3, 2")) + held(["1, 1, 6"]) + static("*CLOAD\n3, 3, 1\n")),
    "solid wall": ("wall", lambda: MAT + beam(("PIPE", "10, 12")) + held(["1, 1, 6"]) + static("*CLOAD\n3, 3, 1\n")),
    "direction": ("direction", lambda: MAT + beam(up=(1, 0, 0)) + held(["1, 1, 6"]) + static("*CLOAD\n3, 3, 1\n")),
    "no section": ("SECTION", lambda: MAT + beam().split("*BEAM")[0] + held(["1, 1, 6"]) + static("*CLOAD\n3, 3, 1\n")),
    "large": ("NLGEOM", lambda: MAT + beam() + held(["1, 1, 6"]) + static("*CLOAD\n3, 3, 1\n").replace("*STEP", "*STEP, NLGEOM")),
    "heat": ("emperature", lambda: MAT + beam() + "*NSET, NSET=N, GENERATE\n1, 3\n*INITIAL CONDITIONS, TYPE=TEMPERATURE\nN, 20\n" + held(["1, 1, 6"]) + static("*CLOAD\n3, 3, 1\n")),
    "plastic": ("lastic", lambda: MAT + "*PLASTIC\n300, 0\n400, 0.1\n" + beam() + held(["1, 1, 6"]) + static("*CLOAD\n3, 3, 1\n")),
    "face": ("P3", lambda: MAT + beam() + held(["1, 1, 6"]) + static("*DLOAD\nEALL, P3, 1\n")),
    "loose": ("free to move", lambda: MAT + beam() + held(["1, 1, 3"]) + static("*CLOAD\n3, 3, 1\n")),
}


@pytest.mark.parametrize("name", NO)
def test_refused_in_one_sentence(name, tmp_path):
    word, fn = NO[name]; open(tmp_path / "job.inp", "w").write(fn()); rc, why, _, _ = fast(tmp_path); print(rc, why); assert rc in (1, 3) and word in why and why.count(". ") == 0 and not os.path.exists(tmp_path / "job.res"), (rc, why)
