"""Decks of shell elements (src/thinwall.cpp): textbook shells with convergence, and the app's decks (SHELLS of app_decks.py) against CalculiX:
static, natural frequencies, buckling, springs to ground, modes and buckling after a preload, and what is refused.
FASTSOLVE names another solver to test than build/fastsolve; SHELL_DECKS a folder that keeps the decks and the CalculiX results.
References: Timoshenko and Woinowsky-Krieger, "Theory of Plates and Shells", table 35 (clamped plate); MacNeal and Harder, "A proposed standard set of
problems to test finite element accuracy", Finite Elements in Analysis and Design 1 (1985), with the thin twisted beam of Belytschko et al. (1989)."""
import json, math, os, re, subprocess, sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_app_decks as decks

FAST = os.environ.get("FASTSOLVE") or decks.FAST
needs_ccx = pytest.mark.skipif(not os.path.exists(decks.ccx_exe()[0]), reason="ccx not found")
mises = lambda s: np.sqrt(((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) / 2 + 3 * (s[:, 3:] ** 2).sum(1))
FIELDS = {"static": ["displacement", "stress", "reactions"], "modal": ["eigenvalues", "mode_shape", "stress", "effective_mass"], "buckle": ["eigenvalues", "mode_shape"]}


def fast(d, analysis="static", name="job"):  # as the app calls it: (exit code, reason or None, summary, result fields)
    json.dump({"format": 1, "deck": name + ".inp", "result": name + ".res", "analysis": analysis, "must": FIELDS[analysis], "want": [], "threads": 4}, open(os.path.join(d, name + ".json"), "w"))
    r = subprocess.run([FAST, "--job", name + ".json", "--json", name + ".out.json"], cwd=d, capture_output=True, text=True)
    if r.returncode: return r.returncode, ([l[8:] for l in r.stdout.splitlines() if l.startswith("@reason ")] or [r.stderr[-300:]])[-1], None, None
    return 0, None, json.load(open(os.path.join(d, name + ".out.json"))), decks.read_res(os.path.join(d, name + ".res"))


# ---- textbook shells: a regular net of n x m cells, two triangles each ----

ALL = range(1, 7)


def net(n, m, f):  # f(u, v) -> point, u and v from 0 to 1; returns points, elements, (u, v)
    N, Q = 2 * n + 1, 2 * m + 1; uv = np.array([(i / (N - 1), j / (Q - 1)) for i in range(N) for j in range(Q)]); at = lambda p: p[0] * Q + p[1]; el = []
    for i in range(0, N - 1, 2):
        for j in range(0, Q - 1, 2):
            a, b, c, d = (i, j), (i + 2, j), (i + 2, j + 2), (i, j + 2)
            for t in ((a, b, d), (b, c, d)): el.append([at(p) for p in t] + [at(((t[k][0] + t[k - 2][0]) // 2, (t[k][1] + t[k - 2][1]) // 2)) for k in range(3)])
    return np.array([f(*p) for p in uv]), np.array(el), uv


def solved(d, xyz, el, E, nu, t, held, force=(), pressure=0.0, body="", ties=""):  # held: [(mask over the nodes, directions)]; displacement and stress by node
    deck = "*NODE\n" + "".join(f"{i + 1}, {x:.16g}, {y:.16g}, {z:.16g}\n" for i, (x, y, z) in enumerate(xyz)) + "*ELEMENT, TYPE=S6, ELSET=EALL\n" + "".join(f"{k + 1}, " + ", ".join(str(i + 1) for i in c) + "\n" for k, c in enumerate(el))
    deck += f"*MATERIAL, NAME=MAT\n*ELASTIC\n{E:.16g}, {nu:.16g}\n*DENSITY\n1.0\n*SHELL SECTION, ELSET=EALL, MATERIAL=MAT\n{t:.16g}\n*BOUNDARY\n" + "".join(f"{i + 1}, {k}, {k}\n" for mask, dirs in held for i in np.where(mask)[0] for k in dirs) + ties
    deck += "*STEP\n*STATIC\n" + ("*CLOAD\n" + "".join(f"{i + 1}, {k}, {v:.16g}\n" for i, k, v in force) if force else "") + (f"*DLOAD\nEALL, P1, {pressure:.16g}\n" if pressure else "") + body + "*END STEP\n"
    open(os.path.join(d, "job.inp"), "w").write(deck); rc, why, _, r = fast(d); assert rc == 0, why
    return [np.array([r[f, 1, 0][i + 1] for i in range(len(xyz))]) for f in ("displacement", "stress")]


def clamped_plate(d, n, slender):  # a quarter, side 1, uniform pressure
    x, el, _ = net(n, n, lambda u, v: (u / 2, v / 2, 0)); t = 1 / slender; q = t ** 3; D = 1e6 * t ** 3 / 12 / 0.91; e = 1e-9
    u, _ = solved(d, x, el, 1e6, 0.3, t, [(x[:, 0] < e, (1, 5, 6)), (x[:, 1] < e, (2, 4, 6)), ((x[:, 0] > 0.5 - e) | (x[:, 1] > 0.5 - e), ALL)], pressure=q); return abs(u[0, 2]) / (0.00126532 * q / D)


def pinched_cylinder(d, n):  # an eighth, end diaphragms
    R, L, a = 300.0, 600.0, np.pi / 2; x, el, _ = net(n, n, lambda u, v: (R * np.sin(u * a), R * np.cos(u * a), v * L / 2)); e = 1e-6
    u, _ = solved(d, x, el, 3e6, 0.3, 3.0, [(x[:, 0] < e, (1, 5, 6)), (x[:, 1] < e, (2, 4, 6)), (x[:, 2] < e, (3, 4, 5)), (x[:, 2] > L / 2 - e, (1, 2))], [(0, 2, -0.25)]); return -u[0, 1] / 1.8248e-5


def roof(d, n):  # Scordelis-Lo, a quarter under its own weight
    R, L, a = 25.0, 50.0, np.radians(40); x, el, uv = net(n, n, lambda u, v: (R * np.sin(u * a), v * L / 2, R * np.cos(u * a))); e = 1e-6
    u, _ = solved(d, x, el, 4.32e8, 0.0, 0.25, [(x[:, 0] < e, (1, 5, 6)), (x[:, 1] < e, (2, 4, 6)), (x[:, 1] > L / 2 - e, (1, 3))], body="*DLOAD\nEALL, GRAV, 360, 0, 0, -1\n"); return -u[(uv[:, 0] > 1 - e) & (uv[:, 1] < e), 2][0] / 0.3024


def hemisphere(d, n):  # with an 18 degree hole, pulled and pushed at the equator
    a, b = np.pi / 2, np.radians(72); x, el, uv = net(n, n, lambda u, v: (10 * np.cos(v * b) * np.cos(u * a), 10 * np.cos(v * b) * np.sin(u * a), 10 * np.sin(v * b))); e = 1e-6
    A, B = (np.where((abs(uv[:, 0] - k) < e) & (uv[:, 1] < e))[0][0] for k in (0, 1))
    u, _ = solved(d, x, el, 6.825e7, 0.3, 0.04, [(x[:, 0] < e, (1, 5, 6)), (x[:, 1] < e, (2, 4, 6)), (np.arange(len(x)) == A, (3,))], [(A, 1, 1.0), (B, 2, -1.0)]); return u[A, 0] / 0.094


def twisted_beam(d, n, t, k, want):  # turned by 90 degrees over its length, tip force in direction k
    w = lambda u, v, g: (u - 0.5) * 1.1 * g(v * np.pi / 2); x, el, uv = net(max(1, n // 4), n, lambda u, v: (12 * v, w(u, v, np.cos), w(u, v, np.sin))); e = 1e-9
    tip = np.where((uv[:, 1] > 1 - e) & (abs(uv[:, 0] - 0.5) < e))[0][0]; u, _ = solved(d, x, el, 29e6, 0.22, t, [(uv[:, 1] < e, ALL)], [(tip, k, 1.0 if t > 0.1 else 1e-6)]); return u[tip, k - 1] / want


def pressure_ring(d, n, slender):  # a quarter of a long cylinder: peak stress and largest displacement over p R / t and p R^2 / (E t)
    R, a = 100.0, np.pi / 2; x, el, _ = net(n, n, lambda u, v: (R * np.cos(u * a), R * np.sin(u * a), v * R)); t = R / slender; e = 1e-6
    u, s = solved(d, x, el, 2e5, 0.3, t, [(x[:, 0] < e, (1, 5, 6)), (x[:, 1] < e, (2, 4, 6)), (x[:, 2] < e, (3, 4, 5))], pressure=-1 / slender)
    return np.array([mises(s).max(), abs((u[:, :2] * x[:, :2]).sum(1)).max() / R / (R / slender / 2e5 / t * R)])


TEXTBOOK = {  # name: (case, {elements per side: largest error}); coarse to fine
    "plate_100": (lambda d, n: clamped_plate(d, n, 100), {4: 0.04, 8: 0.02, 16: 0.02}),
    "plate_1000": (lambda d, n: clamped_plate(d, n, 1000), {4: 0.04, 8: 0.005, 16: 0.003}),
    "plate_10000": (lambda d, n: clamped_plate(d, n, 10000), {4: 0.05, 8: 0.01, 16: 0.002}),
    "pinched_cylinder": (pinched_cylinder, {4: 0.2, 8: 0.04, 16: 0.04}),
    "roof": (roof, {4: 0.03, 8: 0.01, 16: 0.005}),
    "hemisphere": (hemisphere, {4: 0.2, 8: 0.06, 16: 0.015}),
    "twisted_thick_in": (lambda d, n: twisted_beam(d, n, 0.32, 3, 5.424e-3), {8: 0.025, 16: 0.015, 32: 0.01}),
    "twisted_thick_out": (lambda d, n: twisted_beam(d, n, 0.32, 2, 1.754e-3), {8: 0.015, 16: 0.01, 32: 0.005}),
    "twisted_thin_in": (lambda d, n: twisted_beam(d, n, 0.0032, 3, 5.256e-3), {16: 0.25, 32: 0.04}),
    "ring_100": (lambda d, n: pressure_ring(d, n, 100), {4: 0.06, 8: 0.025, 16: 0.012}),
    "ring_1000": (lambda d, n: pressure_ring(d, n, 1000), {8: 0.025, 16: 0.006}),
}


@pytest.mark.parametrize("name", TEXTBOOK)
def test_textbook_shell(name, tmp_path):
    fn, limits = TEXTBOOK[name]; got = {n: fn(tmp_path, n) for n in limits}; print(name, {n: np.round(g, 4).tolist() for n, g in got.items()})
    assert all(abs(got[n] - 1).max() <= tol for n, tol in limits.items()), got


@pytest.mark.parametrize("tilt", [0, 10, 45, 80])
def test_moment_about_an_edge_between_the_axes(tmp_path, tilt):
    """1000 Nmm about the free edge of a clamped strip 100 x 20 x 2: M L^2 / (2 E I) = 1.875 and 6 M / (b t^2) = 75, however the strip is tilted. The moment then has two parts at each node."""
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt)); x, el, uv = net(10, 2, lambda u, v: (100 * u, 20 * v * c, 20 * v * s)); end = np.where(uv[:, 0] == 1)[0]
    w = dict(zip(end[np.argsort(uv[end, 1])], np.array([1, 4, 2, 4, 1]) / 12)); force = [(i, 4 + k, 1000 * p * a) for i, p in w.items() for k, a in ((1, c), (2, s)) if abs(a) > 1e-9]
    u, S = solved(tmp_path, x, el, 2e5, 0.0, 2.0, [(uv[:, 0] == 0, ALL)], force); print(tilt, np.linalg.norm(u, axis=1).max(), mises(S).max())
    assert abs(np.linalg.norm(u[end], axis=1).max() / 1.875 - 1) < 1e-3 and abs(mises(S).max() / 75 - 1) < 1e-3


def test_two_levels(tmp_path, monkeypatch):
    """The iteration on two levels against the direct factor: on a plate it is made for, and on a thin one where it gives up and the same run goes on with the factor."""
    for slender, way in ((10, "two levels"), (3000, "direct")):
        got = []
        for levels in "01":
            monkeypatch.setenv("FS_THIN_LEVELS", levels); clamped_plate(tmp_path, 24, slender); method = json.load(open(tmp_path / "job.out.json"))["method"]; assert method == (way if levels == "1" else "direct"), (slender, levels, method)
            got.append(decks.read_res(os.path.join(tmp_path, "job.res")))
        for f in ("displacement", "stress", "reactions"):
            a, b = [np.array([r[f, 1, 0][i] for i in sorted(r[f, 1, 0])]) for r in got]; assert abs(b - a).max() <= 1e-3 * abs(a).max(), (slender, f, abs(b - a).max() / abs(a).max())


@pytest.mark.parametrize("levels", ["0", "1", "single"])  # the factor in double precision, the iteration on two levels, the factor in single precision with an iteration
@pytest.mark.parametrize("load", [3, 1])  # 3 turns the loose piece; 1 pulls in its plane and does not, so that an iteration reaches an answer
@pytest.mark.parametrize("way", ["line", "joint"])
def test_turns_like_a_hinge(tmp_path, monkeypatch, way, load, levels):
    """A strip held in position along one line only, and a clamped one whose outer half is joined to it by the positions alone. Joined by the turns too, it is held and solved."""
    monkeypatch.setenv("FS_THIN_LEVELS", "1" if levels == "1" else "0"); monkeypatch.setenv("FS_THIN_SINGLE", str(int(levels == "single"))); x, el, _ = net(10, 10, lambda u, v: (10 * u, 10 * v, 0)); k = len(x); end = [i for i in range(k) if x[i, 0] == 10]; start = [i for i in range(k) if x[i, 0] == 0]; loaded = end
    if way == "line": word, held, ties = "the supports leave the part free to", (1, 2, 3), lambda dirs: ""
    else:
        word, held = "a piece of it can turn like a hinge or hangs on nothing", ALL; x = np.vstack([x, x + (10, 0, 0)]); el = np.vstack([el, el + k])
        ties = lambda dirs: "".join(f"*EQUATION\n2\n{k + b + 1}, {q}, 1, {a + 1}, {q}, -1\n" for a, b in zip(end, start) for q in dirs); loaded = [k + i for i in end]
    pull = [(i, load, 1.0) for i in loaded]; hold = lambda dirs: [(x[:, 0] == 0, dirs)]
    with pytest.raises(AssertionError, match=word): solved(tmp_path, x, el, 1e6, 0.3, 1.0, hold(held), pull, ties=ties((1, 2, 3)))
    assert not (tmp_path / "job.res").exists()
    solved(tmp_path, x, el, 1e6, 0.3, 1.0, hold(ALL), pull, ties=ties((1, 2, 3, 4, 5))); info = json.load(open(tmp_path / "job.out.json")); assert info["method"] == ("two levels" if levels == "1" else "direct") and (info.get("shift", 0) > 0) == (levels == "single")


def test_static_in_single_precision(tmp_path, monkeypatch):
    """The factor in single precision with its iteration against the one in double, from a thick plate to a very thin one, which stays in double: its bending drowns in the rounding, and the iteration would take longer. And a tube, which is stiff along its wall and soft across it."""
    cases = [lambda s=s: clamped_plate(tmp_path, 24, s) for s in (10, 100, 1000, 10000)] + [lambda: uneven_ring(tmp_path, 12, 100), lambda: uneven_ring(tmp_path, 12, 1000)]; used = []
    for k, case in enumerate(cases):
        got = []
        for single in "01":
            monkeypatch.setenv("FS_THIN_SINGLE", single); case(); got.append(decks.read_res(os.path.join(tmp_path, "job.res"))); shift = json.load(open(tmp_path / "job.out.json")).get("shift", 0)
        used.append(shift > 0)
        for f in ("displacement", "stress", "reactions"):
            a, b = [np.array([r[f, 1, 0][i] for i in sorted(r[f, 1, 0])]) for r in got]; off = abs(b - a).max() / abs(a).max(); print(k, shift, f, "%.1e" % off); assert off <= 1e-4, (k, f, off)
    assert used[0] and not used[3], used


@pytest.mark.parametrize("way", ["single", "levels"])  # the factor in single precision, the iteration on two levels
@pytest.mark.parametrize("soft", [1.0, 1e-3, 1e-5])
def test_hardly_held(tmp_path, monkeypatch, soft, way):
    """A strip joined to a clamped one like a hinge, its free corner on a spring far softer than the sheet, pulled hard along its plane and pushed a little across: nearly all of the answer is the turn on the spring, which the iteration must not take for done."""
    x, el, _ = net(10, 10, lambda u, v: (10 * u, 10 * v, 0)); k = len(x); a, b = np.where(x[:, 0] == 10)[0], np.where(x[:, 0] == 0)[0]; x = np.vstack([x, x + (10, 0, 0)]); el = np.vstack([el, el + k])
    ties = "".join(f"*EQUATION\n2\n{k + j + 1}, {q}, 1, {i + 1}, {q}, -1\n" for i, j in zip(a, b) for q in (1, 2, 3)) + f"*ELEMENT, TYPE=SPRING1, ELSET=KS\n900001, {k + a[0] + 1}\n*SPRING, ELSET=KS\n3\n{soft}\n"
    pull = [(k + i, d, v) for i in a for d, v in ((1, 1.0), (3, 1e-4))]; got = []
    for on in "01": monkeypatch.setenv("FS_THIN_SINGLE", on if way == "single" else "0"); monkeypatch.setenv("FS_THIN_LEVELS", on if way == "levels" else "0"); got.append(solved(tmp_path, x, el, 1e6, 0.3, 1.0, [(x[:, 0] == 0, ALL)], pull, ties=ties))
    off = [abs(q - p).max() / abs(p).max() for p, q in zip(*got)]; print(soft, got[0][0][k + a[0]], off, json.load(open(tmp_path / "job.out.json"))["method"]); assert max(off) <= 1e-5


def uneven_ring(d, n, slender, whole=False):  # a tube under pressure on a net whose inner nodes are moved at random: a quarter, or that and its mirror image; its even radial displacement
    R, a = 100.0, np.pi / 2; q, el, uv = net(n, n, lambda u, v: (u, v, 0.0)); g = np.random.default_rng(0)
    for c in np.unique(el[:, :3]):
        for j in (0, 1):
            if 0 < uv[c, j] < 1: q[c, j] += g.uniform(-.25, .25) / n
    for e in el:
        for j in range(3): q[e[3 + j]] = (q[e[j]] + q[e[(j + 1) % 3]]) / 2
    x = np.stack([R * np.cos(q[:, 0] * a), R * np.sin(q[:, 0] * a), q[:, 1] * R], 1); x[abs(x) < 1e-9] = 0; k = len(x)
    if whole:  # mirrored at x = 0, where both halves share the nodes
        rim = x[:, 0] == 0; at = np.where(rim, np.arange(k), k + np.cumsum(~rim) - 1); el = np.vstack([el, at[el[:, [0, 2, 1, 5, 4, 3]]]]); x = np.vstack([x, x[~rim] * (-1, 1, 1)])
    u, s = solved(d, x, el, 2e5, 0.3, R / slender, [(x[:, 1] == 0, (2, 4, 6)), (x[:, 2] == 0, (3, 4, 5)), (x[:, 0] == 0, (1,) if whole else (1, 5, 6))], pressure=-1.0)
    return u[:k], s[:k][x[:k, 0] > 0], (u[:k, :2] * x[:k, :2]).sum(1) / R  # the stress without the shared edge, where the half has the mean of both sides


def test_quarter_of_a_tube(tmp_path):
    """An edge of symmetry: the quarter is the same part as the half, whatever its net. And the pressure moves the tube evenly."""
    (u, s, r), (U, S, _) = uneven_ring(tmp_path, 12, 100), uneven_ring(tmp_path, 12, 100, whole=True); gap = [abs(a - b).max() / abs(b).max() for a, b in ((u, U), (s, S))]; thin = uneven_ring(tmp_path, 12, 1000)[2]
    print("quarter against half: displacement %.1e, stress %.1e; uneven by %.1e and, R / t = 1000, %.1e" % (*gap, np.ptp(r) / r.mean(), np.ptp(thin) / thin.mean())); assert max(gap) < 1e-7 and np.ptp(r) < 2e-3 * abs(r.mean()) and np.ptp(thin) < 0.1 * abs(thin.mean())


# ---- a sheet of fibres: plate theory ----

@pytest.mark.parametrize("angle", [0, 90])
def test_fibre_plate(tmp_path, angle):
    """Simply supported plate a x b, fibres along x or y: frequencies pi/2 sqrt((D11 (m/a)^4 + 2 (D12 + 2 D66) (m n / a b)^2 + D22 (n/b)^4) / (rho t)) and,
    pressed along x, the force per width (pi/b)^2 (D11 (m b/a)^2 + 2 (D12 + 2 D66) + D22 (a / m b)^2): R. M. Jones, Mechanics of Composite Materials, 2nd ed., chapter 5."""
    a, b, t, E1, E2, n12, G, rho = 200.0, 150.0, 1.0, 135000.0, 10000.0, 0.3, 5000.0, 1.6e-9; q = t ** 3 / 12 / (1 - n12 ** 2 * E2 / E1); D11, D22 = (E1 * q, E2 * q)[::1 if angle == 0 else -1]; H = 2 * (n12 * E2 * q + 2 * G * t ** 3 / 12)
    x, el, uv = net(48, 36, lambda u, v: (a * u, b * v, 0)); e = 1e-9; edge = (uv < e).any(1) | (uv > 1 - e).any(1); at = lambda u, v: np.where((abs(uv - (u, v)) < e).all(1))[0][0] + 1; push = ""
    for side, s in ((0, 1), (1, -1)):
        for k, i in enumerate(np.where(abs(uv[:, 0] - side) < e)[0]): push += f"{i + 1}, 1, {s * b / 36 / 6 * (4 if k % 2 else 1 if k in (0, 72) else 2):.12g}\n"
    deck = "*NODE\n" + "".join(f"{i + 1}, {p[0]:.16g}, {p[1]:.16g}, 0\n" for i, p in enumerate(x)) + "*ELEMENT, TYPE=S6, ELSET=EALL\n" + "".join(f"{k + 1}, " + ", ".join(str(i + 1) for i in c) + "\n" for k, c in enumerate(el))
    deck += f"*ORIENTATION, NAME=OR, SYSTEM=RECTANGULAR\n{'1, 0, 0, 0, 1, 0' if angle == 0 else '0, 1, 0, -1, 0, 0'}\n*MATERIAL, NAME=MAT\n*ELASTIC, TYPE=ENGINEERING CONSTANTS\n{E1}, {E2}, {E2}, {n12}, {n12}, 0.45, {G}, {G}\n3500\n*DENSITY\n{rho}\n"
    deck += f"*SHELL SECTION, ELSET=EALL, MATERIAL=MAT, ORIENTATION=OR\n{t}\n*BOUNDARY\n" + "".join(f"{i + 1}, 3, 3\n" for i in np.where(edge)[0]) + "".join(f"{i + 1}, {5 - k}, {5 - k}\n" for k in (1, 0) for i in np.where((uv[:, 1 - k] < e) | (uv[:, 1 - k] > 1 - e))[0]) + f"{at(0.5, 0)}, 1, 1\n{at(0, 0.5)}, 2, 2\n{at(1, 0.5)}, 2, 2\n"
    got = []
    for what, steps, key in (("modal", "*STEP\n*FREQUENCY\n4\n*NODE FILE\nU\n*END STEP\n", "freq_hz"), ("buckle", f"*STEP\n*BUCKLE\n1\n*CLOAD\n{push}*NODE FILE\nU\n*END STEP\n", "buckling_factors")):
        open(os.path.join(tmp_path, "job.inp"), "w").write(deck + steps); rc, why, info, _ = fast(tmp_path, what); assert rc == 0, why; got.append(np.array(info[key]))
    M = range(1, 6); f = sorted(np.pi / 2 * np.sqrt((D11 * (m / a) ** 4 + H * (m * n / a / b) ** 2 + D22 * (n / b) ** 4) / rho / t) for m in M for n in M)[:4]; N = min((np.pi / b) ** 2 * (D11 * (m * b / a) ** 2 + H + D22 * (a / m / b) ** 2) for m in M)
    print(angle, got, f, N); assert abs(got[0][:4] / f - 1).max() <= 0.005 and abs(got[1][0] / N - 1) <= 0.005


def bend(d, k, solver):  # two flanges and a quarter bend with k elements around it, the fibres along the strip; the tip is pushed across the second flange
    L, R, W = 30.0, 6.0, 20.0; at = lambda s: (L * s, 0) if s <= 1 else (L + R * np.sin((s - 1) * np.pi / 2), R - R * np.cos((s - 1) * np.pi / 2)) if s <= 2 else (L + R, R + L * (s - 2)); m = max(2, k)
    x, el, uv = net(3 * k, m, lambda u, v: (at(3 * u)[0], W * v, at(3 * u)[1])); d = os.path.join(d, f"{solver}{k}"); os.makedirs(d); e = 1e-9; tip = np.where(uv[:, 0] > 1 - e)[0]; w = [(1 if v in (0, 2 * m) else 4 if v % 2 else 2) / 6 / m for v in np.rint(2 * m * uv[tip, 1]).astype(int)]
    open(os.path.join(d, "job.inp"), "w").write("*NODE, NSET=NALL\n" + "".join(f"{i + 1}, {p[0]:.12g}, {p[1]:.12g}, {p[2]:.12g}\n" for i, p in enumerate(x)) + "*ELEMENT, TYPE=S6, ELSET=EALL\n" + "".join(f"{i + 1}, " + ", ".join(str(n + 1) for n in c) + "\n" for i, c in enumerate(el)) + "*MATERIAL, NAME=MAT\n" + decks.ENG
        + "*SHELL SECTION, ELSET=EALL, MATERIAL=MAT\n2\n*BOUNDARY\n" + "".join(f"{i + 1}, 1, 6\n" for i in np.where(uv[:, 0] < e)[0]) + "*STEP\n*STATIC\n*CLOAD\n" + "".join(f"{i + 1}, 1, {-20 * q:.12g}\n" for i, q in zip(tip, w)) + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")
    if solver == "ccx": decks.solve_ccx(d); return decks.read_frd(os.path.join(d, "ref.frd"))["DISP"][0][1][:, 0].min()
    rc, why, _, r = fast(d); assert rc == 0, why; u = r["displacement", 1, 0]; return min(u[i + 1][0] for i in tip)


@needs_ccx
def test_fibres_around_a_bend(tmp_path):
    """The fibres follow the bend at once; CalculiX comes to the same deflection from above, 11.5 % too much with 2 elements around the bend and 0.3 % with 16."""
    got = {k: bend(tmp_path, k, "fast") for k in (2, 4, 8)}; ref = {k: bend(tmp_path, k, "ccx") for k in (4, 8, 16)}; print(got, ref)
    assert max(abs(got[k] / got[8] - 1) for k in (2, 4)) <= 0.01 and abs(ref[16] / got[8] - 1) <= 0.005 and abs(ref[4] / got[8] - 1) > abs(ref[8] / got[8] - 1) > abs(ref[16] / got[8] - 1)


def test_fibre_axes_of_a_tube(made):
    """Axis 1 of a cylindrical system stands on the wall of a tube: axis 3, along the tube, is laid into the wall instead. (CalculiX: 0.1 degrees off the normal is not
    "stands" any more, which the curved net misses, and the axes of its elements then point anywhere.)"""
    f = {n: fast(made(n)[0], "modal")[2]["freq_hz"] for n in ("fibre_tube_modes", "fibre_radial")}; a, b = f.values(); assert max(abs(x / y - 1) for x, y in zip(a, b)) <= 1e-6, f


# ---- decks of the app, and the same decks with cards the app writes next ----

STEP, CARDS = "*STEP\n", "*BOUNDARY\n"
SHOW = "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
MODES = "*STEP, PERTURBATION\n*FREQUENCY\n6\n*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"


def model(t):  # the deck up to its first step, with a density, and the reference node of the end that the force acts on
    t = t[:t.index("*STEP\n")]; return t if "*DENSITY" in t else decks.edit(t, ("*SHELL SECTION", "*DENSITY\n7.85e-9\n*SHELL SECTION")), re.search(r"REF NODE=(\d+)", t)[1]


def loose_end(t): return re.sub(r"\*RIGID BODY.*\n", "", model(t)[0])


def springs(t, X):  # a soft and a stiff direction in the middle of the strip
    at = [n for n, x in X.items() if 60 < x[0] < 80]
    return decks.edit(t, (CARDS, "".join(f"*ELEMENT, TYPE=SPRING1, ELSET=K{k}\n" + "".join(f"{900000 + 1000 * k + i}, {n}\n" for i, n in enumerate(at)) + f"*SPRING, ELSET=K{k}\n{k}\n{v}\n" for k, v in ((3, 2.5), (2, 40.5))) + CARDS))


def preload(load, base=model):  # a static step with this load, then six modes on top of it; %s is the reference node
    def fn(t, X): m = base(t); m, n = m if base is model else (m, 0); return m + "*STEP\n*STATIC\n" + load.replace("%s", str(n)) + SHOW + MODES
    return fn


def mean_end(t, X):  # the mean deflection of the free end follows a node of its own that carries the force
    end, r = [n for n, x in X.items() if abs(x[0] - 150) < 1e-6], 900001
    return decks.edit(loose_end(t), (CARDS, f"*NODE\n{r}, 0, 0, 0\n*EQUATION\n{len(end) + 1}\n" + "".join(f"{n}, 3, {1 / len(end):.12g}\n" for n in end) + f"{r}, 3, -1.0\n" + CARDS + f"{r}, 1, 2\n")) + f"*STEP\n*STATIC\n*CLOAD\n{r}, 3, -10\n" + SHOW


def fibre(axes, card=decks.ENG, then=None):  # the deck with a fibre material and its axes (none: the global ones), then changed further
    def fn(t, X):
        t = re.sub(r"\*ELASTIC\n[^*]+", lambda _: card, t, count=1)
        if axes: t = decks.edit(t, ("*MATERIAL, NAME=MAT", "*ORIENTATION, NAME=OR, SYSTEM=" + axes + "*MATERIAL, NAME=MAT"), ("ELSET=EALL, MATERIAL=MAT", "ELSET=EALL, MATERIAL=MAT, ORIENTATION=OR"))
        return then(t, X) if then else t
    return fn


# CalculiX lays axis 1 into the sheet and takes the normal as axis 3 (manual 2.21, 6.2.14), for a whole element at its first corner; fastsolve does so at every
# point. On a curved net the two differ, and CalculiX is the one that is off: test_fibres_around_a_bend. These cases get CURVED times the limits.
CURVED = {"fibre_bent_across": 10, "fibre_tube": 20, "fibre_tube_modes": 10, "fibre_tube_buckling": 10}
INPLANE, TILTED, UPRIGHT, ALONG, RADIAL = "RECTANGULAR\n0.8, 0.6, 0, -0.6, 0.8, 0\n", "RECTANGULAR\n1, 0.6, 0.2, -0.3, 1, 0.4\n", "RECTANGULAR\n0, 0, 1, 1, 0.5, 0\n", "RECTANGULAR\n1, 0, 0, 0, 1, 0\n", "CYLINDRICAL\n0, 0, 0, 1, 0, 0\n"
EDITS = {  # name: (case of SHELLS, deck text and node positions -> deck text)
    "springs": ("shell_strip", springs),
    "springs_modes": ("shell_strip", lambda t, X: springs(loose_end(t), X) + MODES.replace(", PERTURBATION", "")),
    "equation": ("shell_strip", mean_end),
    "gravity": ("shell_lbracket", lambda t, X: model(t)[0] + "*STEP\n*STATIC\n*DLOAD\nEALL, GRAV, 981000, 0.6, 0, -0.8\n" + SHOW),
    "spin": ("shell_strip", lambda t, X: loose_end(t) + "*STEP\n*STATIC\n*DLOAD\nEALL, CENTRIF, 1000000, 0, 5, 0, 0, 0, 1\n" + SHOW),
    "pulled_modes": ("shell_strip", preload("*CLOAD\n%s, 1, 1000\n")),
    "pushed_modes": ("shell_strip", preload("*CLOAD\n%s, 1, -70\n")),
    "bent_modes": ("shell_strip", preload("*CLOAD\n%s, 3, -10\n%s, 2, 20\n")),
    "pressed_modes": ("shell_strip", preload("*DLOAD\nEALL, P1, 0.03\n", loose_end)),
    "spinning_modes": ("shell_strip", preload("*DLOAD\nEALL, CENTRIF, 1000000, 0, 5, 0, 0, 0, 1\n", loose_end)),
    "bent_angle_modes": ("shell_lbracket", preload("*CLOAD\n%s, 3, -40\n%s, 1, 30\n")),
    "fibre": ("shell_strip", fibre(INPLANE)),
    "fibre_tilted": ("shell_strip", fibre(TILTED)),
    "fibre_upright": ("shell_strip", fibre(UPRIGHT)),
    "fibre_full": ("shell_strip", fibre(TILTED, decks.OFF)),
    "fibre_global": ("shell_strip", fibre(None, decks.OFF)),
    "fibre_bent_across": ("shell_lbracket", fibre("RECTANGULAR\n0, 1, 0, 1, 0, 0\n")),
    "fibre_tube": ("shell_tube", fibre(ALONG)),
    "fibre_plate_modes": ("shell_simply_modes", fibre(INPLANE)),
    "fibre_tube_modes": ("shell_tube_modes", fibre(ALONG)),
    "fibre_radial": ("shell_tube_modes", fibre(RADIAL)),
    "fibre_pulled_modes": ("shell_strip", fibre(INPLANE, then=preload("*CLOAD\n%s, 1, 1000\n%s, 3, -3\n"))),
    "fibre_buckling": ("shell_strip_buckling", fibre(INPLANE)),
    "fibre_tube_buckling": ("shell_tube_buckling", fibre(ALONG)),
    "loaded_tube_modes": ("shell_tube", preload("*CLOAD\n%s, 1, -20000\n%s, 3, -500\n")),
}


@pytest.fixture(scope="session")
def made(tmp_path_factory):  # (folder of a case, node positions) by name; the app's engine writes all decks in one run
    top = os.path.abspath(os.environ.get("SHELL_DECKS") or tmp_path_factory.mktemp("shells")); names = re.findall(r'^    "(shell_\w+)": ', open(os.path.join(decks.HERE, "app_decks.py")).read(), re.M)
    if names := [n for n in names if not os.path.exists(os.path.join(top, n, "fea", "coarse", "job.inp"))]:
        r = subprocess.run([decks.PIXI, "run", "--frozen", "python", os.path.join(decks.HERE, "app_decks.py"), top, *names], cwd=decks.APP, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    def points(n):  # of the nodes of the shell, not the reference nodes
        p = os.path.join(top, n, "mesh", "part-coarse.inp"); used = {i for e in elements(p) for i in e}
        return {int(k): [float(v) for v in x] for k, *x in (l.split(",") for l in open(p).read().split("*NODE\n", 1)[1].split("*", 1)[0].splitlines()) if int(k) in used}
    def get(name):
        base, fn = EDITS.get(name, (name, None)); d = os.path.join(top, name, "fea", "coarse"); X = points(base)
        if fn:
            os.makedirs(d, exist_ok=True); t = fn(open(os.path.join(top, base, "fea", "coarse", "job.inp")).read().replace("INPUT=../../mesh/", f"INPUT=../../../{base}/mesh/"), X); p = os.path.join(d, "job.inp")
            if not os.path.exists(p) or open(p).read() != t: open(p, "w").write(t)
        return d, X
    get.top = top; return get


def elements(mesh):  # the S6 rows of a mesh file in its order
    return [[int(v) for v in l.split(",")[1:]] for l in open(mesh).read().split("TYPE=S6", 1)[1].split("\n", 1)[1].split("*", 1)[0].splitlines()]


def wedges(frd):  # CalculiX writes a shell as wedges of 15 nodes: corners below, corners above, edges below, upright edges, edges above
    out, on = [], False
    for l in open(frd, encoding="latin-1"):
        if l.startswith("    3C"): on = True
        elif on and l.startswith(" -3"): return out
        elif on and l.startswith(" -1"): out.append([])
        elif on and l.startswith(" -2"): out[-1] += [int(v) for v in l[3:].split()]


def sides(d, base):  # {node: (node below, node above) of CalculiX's wedges} for the nodes where the sheet is not folded
    out = {}
    for c, w in zip(elements(os.path.join(d, "..", "..", "..", base, "mesh", "part-coarse.inp")), wedges(os.path.join(d, "ref.frd"))):
        for i, n in enumerate(c): out.setdefault(n, set()).add((w[i], w[i + 3]) if i < 3 else (w[i + 3], w[i + 9]))
    return {n: next(iter(s)) for n, s in out.items() if len(s) == 1}


def stress_gap(s, S, at):  # the largest difference to CalculiX's stress on the side where that is larger
    out = 0.0
    for n, (a, b) in at.items(): pair = np.array([S[a], S[b]]); vm = mises(pair); out = max(out, min(abs(s[n] - p).max() for p, m in zip(pair, vm) if m >= vm.max() / 1.011))
    return out


def both(made, name, analysis):
    d, X = made(name); decks.solve_ccx(d); rc, why, info, r = fast(d, analysis); assert rc == 0, why
    ref = decks.read_frd(os.path.join(d, "ref.frd")); dat = open(os.path.join(d, "ref.dat")).read(); at = sides(d, EDITS.get(name, (name,))[0]); return info, r, ref, dat, at


@needs_ccx
@pytest.mark.parametrize("name", ["shell_strip", "shell_lbracket", "shell_disc", "shell_clamped", "shell_cylinder", "shell_tube", "springs", "equation", "gravity", "spin", "fibre", "fibre_tilted", "fibre_upright", "fibre_full", "fibre_global", "fibre_bent_across", "fibre_tube"])
def test_static(made, name):
    """Displacement at the middle of the thickness, stress of the side with the larger von Mises stress, sum of the support forces, of every step."""
    info, r, ref, dat, at = both(made, name, "static"); worst = {}; put = lambda k, v: worst.__setitem__(k, max(worst.get(k, 0), float(v))); assert len(ref["DISP"]) == max(k[1] for k in r)
    totals = [np.array([[float(v) for v in l.split()] for l in b.splitlines()]) for b in re.findall(r"forces \(fx,fy,fz\) for set \S+ and time.*\n\n((?: +\d+ .*\n)+)", dat)]
    for k in range(len(ref["DISP"])):
        U, S = ({i: v for i, v in zip(ids.tolist(), val)} for ids, val in (ref["DISP"][k], ref["STRESS"][k])); u, s = r["displacement", k + 1, 0], r["stress", k + 1, 0]; top = max(abs(v).max() for v in U.values()); peak = mises(ref["STRESS"][k][1]).max()
        put("u", max(abs(u[n] - (U[a] + U[b]) / 2).max() for n, (a, b) in at.items()) / top)
        put("s", stress_gap(s, S, at) / peak)
        put("peak", abs(mises(np.array(list(s.values()))).max() / peak - 1))
        if totals: f = r["reactions", k + 1, 0]; put("force", abs(sum(f[int(i)][:3] for i in totals[k][:, 0]) - totals[k][:, 1:].sum(0)).max() / abs(totals[k][:, 1:].sum(0)).max())
    x = CURVED.get(name, 1); print(name, worst); assert worst["u"] <= x * decks.TOL_U and worst["s"] <= x * decks.TOL_S and worst["peak"] <= decks.TOL_S and worst.get("force", 0) <= decks.TOL_RF, worst


@needs_ccx
@pytest.mark.parametrize("name", ["shell_simply_modes", "shell_lbracket_modes", "shell_tube_modes"] + [n for n in EDITS if n.endswith("_modes")])
def test_modes(made, name):
    """Frequencies, shapes, stress of the shapes and effective masses. CalculiX moves a rigid body and the nodes of a fold a little wrongly for the effective mass (test_modal.py): 2 % there."""
    info, r, ref, dat, at = both(made, name, "modal"); dat = dat[dat.index("E I G E N V A L U E"):]; want = np.array([float(l.split()[3]) for l in dat.split("P A R T")[0].splitlines() if re.match(r" +\d+ ", l)]); got = np.array(info["freq_hz"])
    assert len(got) >= len(want) >= 6; x = CURVED.get(name, 1); shapes = len(want) - (x > 1); err = abs(got[:len(want)] / want - 1).max(); ids = list(at); A, B, st = [], [], 0.0
    for k in range(len(want)):
        U = dict(zip(ref["DISP"][k - len(want)][0].tolist(), ref["DISP"][k - len(want)][1])); s = max(q[1] for q in r); m = r["mode_shape", s, k + 1]
        A.append(np.concatenate([m[n] for n in ids])); B.append(np.concatenate([(U[a] + U[b]) / 2 for a, b in at.values()]))
        if "STRESS" not in ref or min(abs(want[j] / want[k] - 1) for j in range(len(want)) if j != k) < 1e-2 or k == len(want) - 1: continue  # not asked for, or a twin: any mixture of the two is a mode
        i, v = ref["STRESS"][k - len(want)]; st = max(st, stress_gap({n: q * (A[-1] @ B[-1]) / (A[-1] @ A[-1]) for n, q in r["stress", s, k + 1].items()}, dict(zip(i.tolist(), v)), at) / mises(v).max())
    A, B = ([v / np.linalg.norm(v) for v in q] for q in (A, B)); same = min(sum((a @ B[j]) ** 2 for j in range(len(want)) if abs(want[j] / w - 1) < 1e-3) for a, w in list(zip(A, want))[:shapes])  # the last of the fibre tube has its twin outside the list
    mass = np.array([[float(v) for v in l.split()[1:4]] for l in dat.split("E F F E C T I V E")[1].split("T O T A L")[0].splitlines() if re.match(r" +\d+ ", l)]).sum(0); m = np.array(info["effective_mass"])[:len(want), :3].sum(0)
    print(name, np.round(got, 3), "worst %.1e  shapes %.5f  stress %.1e  mass %.1e" % (err, same, st, abs(m - mass).max() / mass.max())); rigid = "*RIGID" in open(os.path.join(made(name)[0], "job.inp")).read() or "lbracket" in name
    assert err <= x * 1e-4 and same >= 0.999 and st <= x * decks.TOL_S and abs(m - mass).max() <= (2e-2 if rigid else 1e-3) * mass.max(), (got, want)


@pytest.mark.parametrize("joint", [False, True])
def test_modes_in_single_precision(tmp_path, monkeypatch, joint):
    """The factor in single precision against the one in double: a free sheet with its six motions, and a clamped one with a piece that turns like a hinge."""
    x, el, _ = net(16, 16, lambda u, v: (200 * u, 200 * v, 0)); ties = ""; k = len(x)
    if joint: ties = "".join(f"*EQUATION\n2\n{k + b + 1}, {q}, 1, {a + 1}, {q}, -1\n" for a, b in zip(np.where(x[:, 0] == 200)[0], np.where(x[:, 0] == 0)[0]) for q in (1, 2, 3)); x = np.vstack([x, x + (200, 0, 0)]); el = np.vstack([el, el + k])
    deck = "*NODE, NSET=NALL\n" + "".join(f"{i + 1}, {p[0]:.16g}, {p[1]:.16g}, 0\n" for i, p in enumerate(x)) + "*ELEMENT, TYPE=S6, ELSET=EALL\n" + "".join(f"{k + 1}, " + ", ".join(str(i + 1) for i in c) + "\n" for k, c in enumerate(el)) + "*MATERIAL, NAME=MAT\n*ELASTIC\n210000, 0.3\n*DENSITY\n7.85e-9\n*SHELL SECTION, ELSET=EALL, MATERIAL=MAT\n3\n"
    if joint: deck += "*BOUNDARY\n" + "".join(f"{i + 1}, 1, 6\n" for i in np.where(x[:, 0] == 0)[0]) + ties
    open(tmp_path / "job.inp", "w").write(deck + "*STEP\n*FREQUENCY\n12\n*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"); got = []
    for single in "01":
        monkeypatch.setenv("FS_THIN_SINGLE", single); rc, why, info, _ = fast(tmp_path, "modal"); assert rc == 0, why; got.append((np.array(info["freq_hz"]), info["shift"]))
    (a, s), (b, t) = got; still = 1 if joint else 6; print(a, b, s, t); assert t > 2 * s and t > 0 and len(a) == len(b) == 12  # the shift tells which factor it was
    assert max(a[still - 1], b[still - 1]) < 1e-3 * a[still] and abs(b[still:] / a[still:] - 1).max() <= 1e-5


@needs_ccx
def test_free_sheet(tmp_path, monkeypatch):
    """A sheet that nothing holds: its six free motions and the elastic modes after them. Asked for in single precision, which lost one of the six on it."""
    monkeypatch.setenv("FS_THIN_SINGLE", "1")
    x, el, _ = net(48, 48, lambda u, v: (200 * u, 200 * v, 0)); deck = "*NODE, NSET=NALL\n" + "".join(f"{i + 1}, {p[0]:.16g}, {p[1]:.16g}, 0\n" for i, p in enumerate(x)) + "*ELEMENT, TYPE=S6, ELSET=EALL\n" + "".join(f"{k + 1}, " + ", ".join(str(i + 1) for i in c) + "\n" for k, c in enumerate(el))
    open(os.path.join(tmp_path, "job.inp"), "w").write(deck + "*MATERIAL, NAME=MAT\n*ELASTIC\n210000, 0.3\n*DENSITY\n7.85e-9\n*SHELL SECTION, ELSET=EALL, MATERIAL=MAT\n0.1\n*STEP\n*FREQUENCY\n10\n*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")
    rc, why, info, _ = fast(tmp_path, "modal"); assert rc == 0, why; got = np.array(info["freq_hz"]); ccx, env = decks.ccx_exe(); r = subprocess.run([ccx, "job"], cwd=tmp_path, env=env, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-800:]
    dat = open(os.path.join(tmp_path, "job.dat")).read(); want = np.array([float(l.split()[3]) for l in dat[dat.index("E I G E N V A L U E"):].split("P A R T")[0].splitlines() if re.match(r" +\d+ ", l)])
    print(got, want); assert len(got) == 10 and len(want) >= 10 and got[:6].max() < 1e-3 * got[6] and want[:6].max() < 0.05 * want[6] and abs(got[6:] / want[6:10] - 1).max() <= 1e-3, (got, want)


@needs_ccx
@pytest.mark.parametrize("name", ["shell_strip_buckling", "shell_tube_buckling", "fibre_buckling", "fibre_tube_buckling"])
def test_buckling(made, name):
    """Every factor, the twins of the tubes too."""
    info, r, ref, dat, at = both(made, name, "buckle"); want = np.array([float(l.split()[1]) for l in dat.splitlines() if re.fullmatch(r" +\d+ +\S+", l)]); got = np.array(info["buckling_factors"]); assert len(got) == len(want) and (np.diff(got) >= 0).all()
    err = abs(got / want - 1).max(); print(name, err, got, want); assert err <= CURVED.get(name, 1) * 1e-4, (got, want)


def grows(load, n, before="", per=", PERTURBATION"):  # n buckling factors of this load, on top of a static step with the load `before` (none: of the unloaded part)
    return ("*STEP\n*STATIC\n" + before + SHOW if before else "") + f"*STEP{per if before else ''}\n*BUCKLE\n{n}\n{load}*NODE FILE\nU\n*END STEP\n"


AFTER = {  # name: (case, load that stays, load that grows, factors, what the first load takes off each factor where that is known); $n: the reference node, $p: a pressure inwards
    "pushed": ("shell_strip", "*CLOAD\n$n, 1, -75\n", "*CLOAD\n$n, 1, -100\n", 2, 0.75),
    "pulled": ("shell_strip", "*CLOAD\n$n, 1, 100\n", "*CLOAD\n$n, 1, -100\n", 2, -1.0),
    "moved": ("shell_strip", "*BOUNDARY\n$n, 1, 1, -0.0027\n", "*BOUNDARY\n$n, 1, 1, 0\n*DLOAD\nEALL, GRAV, 1e7, -1, 0, 0\n", 2, None),
    "squeezed": ("shell_tube", "*DLOAD\nEALL, P1, $p25\n", "*DLOAD\nEALL, P1, $p10\n", 4, 2.5),
}


@needs_ccx
@pytest.mark.parametrize("name", AFTER)
def test_buckling_after_preload(made, monkeypatch, name):
    """The factors on top of a load that stays, about half the lowest buckling load: 0.1 % from CalculiX, or no further than without that load. Without PERTURBATION it is forgotten.
    Squeezed: the pressure turns with the wall, which CalculiX leaves out (test_pressure_that_turns): its factors are higher."""
    monkeypatch.setitem(FIELDS, "buckle", FIELDS["buckle"] + ["displacement", "stress"]); case, stays, load, n, less = AFTER[name]; _, X = made(case); text = open(os.path.join(made.top, case, "fea", "coarse", "job.inp")).read()
    head, ref = model(text.replace("INPUT=../../mesh/", f"INPUT=../../../{case}/mesh/")); a, b, c = (np.array(X[i]) for i in elements(os.path.join(made.top, case, "mesh", "part-coarse.inp"))[0][:3])
    fill = lambda s: s.replace("$n", ref).replace("$p", "-" if (np.cross(b - a, c - a) * (0, *a[1:])).sum() > 0 else ""); stays, load = fill(stays), fill(load); err, f = [], []
    for k, steps in enumerate((grows(load, n), grows(load, n, stays))):
        d = os.path.join(made.top, f"{name}_after_{k}", "fea", "coarse"); os.makedirs(d, exist_ok=True); open(os.path.join(d, "job.inp"), "w").write(head + steps); decks.solve_ccx(d); rc, why, info, r = fast(d, "buckle"); assert rc == 0, why
        want = np.array([float(l.split()[1]) for l in open(os.path.join(d, "ref.dat")) if re.fullmatch(r" +\d+ +\S+", l.rstrip("\n"))]); f.append(np.array(info["buckling_factors"])); assert len(f[k]) == len(want) == n; err.append(abs(f[k] / want - 1).max()); print(name, k, err[k], f[k], want)
    u = np.array(list(r["displacement", 1, 0].values())); assert abs(u).max() > 0 and ("stress", 1, 0) in r and ("mode_shape", 2, n) in r and ("mode_shape", 1, 1) not in r
    assert abs(f[1][0] / f[0][0] - 1) >= 0.2 and (name == "squeezed" and (f[1] < want).all() or err[1] <= max(1e-3, err[0])) and (less is None or abs((f[0] - less) / f[1] - 1).max() <= 1e-3), (err, f)
    def again(steps): open(os.path.join(d, "job.inp"), "w").write(head + steps); rc, why, info, _ = fast(d, "buckle"); assert rc == 0, why; return np.array(info["buckling_factors"])
    d = os.path.join(made.top, f"{name}_after_2"); os.makedirs(d, exist_ok=True); head = head.replace("INPUT=../../../", "INPUT=../"); assert abs(again(grows(load, n, stays, "")) / f[0] - 1).max() <= 1e-7
    if name == "moved": assert abs(again(grows(load.split("0\n", 1)[1], n, stays)) / f[1] - 1).max() <= 1e-7  # a support that is not named again stays where it is


def sheet(x, el, t, held, steps, E=1e7, nu=0.3):  # held: [(mask over the nodes, directions)]; the first buckling factor
    return ("*NODE, NSET=NALL\n" + "".join(f"{i + 1}, {p[0]:.16g}, {p[1]:.16g}, {p[2]:.16g}\n" for i, p in enumerate(x)) + "*ELEMENT, TYPE=S6, ELSET=EALL\n" + "".join(f"{k + 1}, " + ", ".join(str(i + 1) for i in c) + "\n" for k, c in enumerate(el))
            + f"*MATERIAL, NAME=MAT\n*ELASTIC\n{E}, {nu}\n*SHELL SECTION, ELSET=EALL, MATERIAL=MAT\n{t}\n*BOUNDARY\n" + "".join(f"{i + 1}, {k}, {k}\n" for mask, dirs in held for i in np.where(mask)[0] for k in dirs) + steps)


def first(d, text): open(os.path.join(d, "job.inp"), "w").write(text); rc, why, info, _ = fast(d, "buckle"); assert rc == 0, why; assert ("*DLOAD" in text) == ("pressure_turns" in info); return info["buckling_factors"][0]


def test_pressure_that_turns(tmp_path):
    """A quarter of a ring and of a long tube under pressure from outside: 3 EI / R^3 and E / (4 (1 - nu^2)) (t / R)^3, not the 4 instead of 3 of a pressure that keeps its direction; and with 1 of it before the step."""
    x, el, _ = net(24, 2, lambda u, v: (100 * math.cos(u * math.pi / 2), 100 * math.sin(u * math.pi / 2), 8 * v)); a, b, c = x[el[0][:3]]; p = "-1" if np.cross(b - a, c - a) @ (a * (1, 1, 0)) > 0 else "1"; e = 1e-6; load = f"*DLOAD\nEALL, P1, {p}\n"
    ends = [(abs(x[:, 1]) < e, (2, 4, 6)), (abs(x[:, 0]) < e, (1, 5, 6))]; ring, tube = ends + [(x[:, 2] < e, (3,))], ends + [((x[:, 2] < e) | (x[:, 2] > 8 - e), (3, 4, 5))]
    got = {(n, k): first(tmp_path, sheet(x, el, 1, h, s)) for n, h in (("ring", ring), ("tube", tube)) for k, s in enumerate((grows(load, 1), grows(load, 1, load)))}; print(got)
    assert abs(got["ring", 0] / 2.5 - 1) < 0.01 and abs(got["tube", 0] / (2.5 / 0.91) - 1) < 0.01 and all(abs((got[n, 1] + 1) / got[n, 0] - 1) < 5e-3 for n in ("ring", "tube"))


def test_pressure_that_turns_on_slanted_planes(tmp_path):
    """The ring turned by 30 degrees, its planes of symmetry as equations n . u = 0 of one node each: they hold it as supports do. Read as free edges they gave 4.34 in place of 2.5."""
    x, el, _ = net(24, 2, lambda u, v: (100 * math.cos(u * math.pi / 2 + math.pi / 6), 100 * math.sin(u * math.pi / 2 + math.pi / 6), 8 * v)); a, b, c = x[el[0][:3]]; p = "-1" if np.cross(b - a, c - a) @ (a * (1, 1, 0)) > 0 else "1"; q, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    lo, hi = abs(q * x[:, 1] - s * x[:, 0]) < 1e-6, abs(q * x[:, 0] + s * x[:, 1]) < 1e-6; rows = "".join(f"*EQUATION\n2\n{i + 1}, 1, {f:.15g}, {i + 1}, 2, {g:.15g}\n" for m, f, g in ((lo, -s, q), (hi, q, s)) for i in np.where(m)[0])
    got = first(tmp_path, sheet(x, el, 1, [(lo | hi, (6,)), (x[:, 2] < 1e-6, (3,))], rows + grows(f"*DLOAD\nEALL, P1, {p}\n", 1))); print(got); assert abs(got / 2.5 - 1) < 0.01


def test_pressure_on_a_strip(tmp_path):
    """A bent strip, clamped at one end, under pressure. Its sides held as planes of symmetry allow the same folds as free sides without Poisson's ratio: the end between two parallel planes has the direction of the whole strip. And a flat strip that a moment bends to the same shape before the step feels the pressure on the bent wall: 93.27 and -24.71 come from a separate model, a row of 200 sections in the plane (with the pressure of the flat wall and half of its turning: 155.0 and -16.72). It is not the bent strip, which has no stress."""
    k, sides = 0.002, (2, 4); case = lambda bent: net(24, 2, lambda u, v: (100 * u, 10 * v, k * (100 * u) ** 2 / 2 if bent else 0.0))[:2]; got = {}
    for free in (0, 1):
        for bent in (1, 0):
            x, el = case(bent); tip = np.where(x[:, 0] > 100 - 1e-6)[0]; tip = tip[np.argsort(x[tip, 1])]; M = -k * 1e7 * 10 / 12
            before = None if bent else "*CLOAD\n" + "".join(f"{i + 1}, 5, {M * w / 12:.12g}\n" for i, w in zip(tip, (1, 4, 2, 4, 1)))
            text = sheet(x, el, 1, [(x[:, 0] < 1e-6, ALL), (x[:, 0] > 1e-6, sides[free:])], grows("*DLOAD\nEALL, P1, 1\n", 4, before) if before else grows("*DLOAD\nEALL, P1, 1\n", 4), nu=0.0)
            open(tmp_path / "job.inp", "w").write(text); rc, why, info, _ = fast(str(tmp_path), "buckle"); assert rc == 0 and "pressure_turns" in info, why; f = info["buckling_factors"]; got[free, bent] = (min(v for v in f if v > 0), max(v for v in f if v < 0)); print(free, bent, f)
    assert all(abs(got[0, b][i] / got[1, b][i] - 1) < 0.02 for b in (0, 1) for i in (0, 1)), got
    assert all(abs(got[0, 0][i] / (93.27, -24.71)[i] - 1) < 0.01 for i in (0, 1)), got


def lid(bulge, n):  # a square tube with a lid that is flat, domed or hollow, n cells a side: nodes, elements, the first element of the lid, its load
    q, H = 10.0, 200.0; f = [net(12, n, lambda u, v, k=k: ((q * v, 0, H * u), (q, q * v, H * u), (q - q * v, q, H * u), (0, q - q * v, H * u))[k]) for k in range(4)] + [net(n, n, lambda u, v: (q * u, q * v, H + 16 * bulge * u * (1 - u) * v * (1 - v)))]; all_x = np.vstack([a[0] for a in f]).round(9)
    x, at = np.unique(all_x, axis=0, return_inverse=True); at = at.ravel(); n0 = np.cumsum([0] + [len(a[0]) for a in f]); el = np.vstack([at[a[1] + n0[k]] for k, a in enumerate(f)]); walls = len(el) - len(f[4][1])
    def load(p, side=0.0):
        t = "*DLOAD\n"
        for k, c in enumerate(el):
            a, b, g = x[c[:3]]; out = np.cross(b - a, g - a) @ (((a + b + g) / 3) - (q / 2, q / 2, H / 2)) > 0; v = p if k >= walls else side
            if v: t += f"{k + 1}, P1, {-v if out else v}\n"
        return t
    return x, el, load, [(x[:, 2] < 1e-6, ALL)]


@needs_ccx
def test_pressure_on_a_free_end(tmp_path):
    """A square tube with a flat lid that is pressed: the pressure keeps its direction there, as in CalculiX, also with 0.001 of it on the walls and with half of it before the step."""
    x, el, load, base = lid(0, 2)
    alone = first(tmp_path, sheet(x, el, 1, base, grows(load(1), 1), 1e5)); small = first(tmp_path, sheet(x, el, 1, base, grows(load(1, 1e-3), 1), 1e5)); half = first(tmp_path, sheet(x, el, 1, base, grows(load(1), 1, load(alone / 2)), 1e5))
    open(tmp_path / "job.inp", "w").write(sheet(x, el, 1, base, grows(load(1), 1).replace("*BUCKLE\n1", "*BUCKLE\n1, 1e-8"), 1e5)); decks.solve_ccx(str(tmp_path)); want = next(float(l.split()[1]) for l in open(tmp_path / "ref.dat") if re.fullmatch(r" +\d+ +\S+", l.rstrip("\n"))); print(alone, small, half, want)
    assert abs(alone / want - 1) < 5e-3 and abs(small / alone - 1) < 5e-3 and abs(2 * half / alone - 1) < 0.01


def test_pressure_on_a_curved_free_end(tmp_path):
    """The same lid domed or hollow: the resultant is the pressure times the area inside the rim of the pressed face, half a thickness off the middle face, and only that changes the factor. CalculiX leaves out the moment of the volume under the dome and is 1 % off."""
    force = []
    for bulge in (0, 1, -1):
        x, el, load, base = lid(bulge, 4); s = np.linspace(0, 1, 2001); slope = 16 * bulge * s * (1 - s) / 10; lean = np.trapezoid(slope / np.sqrt(1 + slope ** 2), s) if hasattr(np, "trapezoid") else np.trapz(slope / np.sqrt(1 + slope ** 2), s)
        force.append(first(tmp_path, sheet(x, el, 1, base, grows(load(1), 1), 1e5)) * (100 - 4 * 10 * 0.5 * lean))
    print(force); assert abs(force[1] / force[0] - 1) < 3e-3 and abs(force[2] / force[0] - 1) < 3e-3


def test_pressure_on_a_sector(tmp_path):
    """A quarter of a ring whose ends are tied by equations: the edge of the pressure has no direction of its own there, so the pressure keeps its direction and the run says so. Then a ring folds at n^2 EI / R^3, and a quarter that repeats allows n = 4 first."""
    x, el, _ = net(16, 2, lambda u, v: (100 * math.cos(u * math.pi / 2), 100 * math.sin(u * math.pi / 2), 8 * v)); x = x.round(12) + 0.0; a, b, c = x[el[0][:3]]; p = "-1" if np.cross(b - a, c - a) @ (a * (1, 1, 0)) > 0 else "1"; e = 1e-6
    here, there = [sorted(np.where(abs(x[:, k]) < e)[0], key=lambda i: x[i, 2]) for k in (1, 0)]; mid = min(range(len(x)), key=lambda i: abs(x[i, 0] - x[i, 1]) + x[i, 2]) + 1
    tie = "*EQUATION\n" + "".join(f"2\n{i + 1}, {k}, 1, {j + 1}, {l}, {f}\n" for i, j in zip(here, there) for k, l, f in ((1, 2, -1), (2, 1, 1), (3, 3, -1), (6, 6, -1)) if k != 3 or x[i, 2] > e) + f"2\n{mid}, 1, 1, {mid}, 2, -1\n"
    text = sheet(x, el, 1, [(x[:, 2] < e, (3,))], tie + grows(f"*DLOAD\nEALL, P1, {p}\n", 1)); open(tmp_path / "job.inp", "w").write(text); rc, why, info, _ = fast(str(tmp_path), "buckle"); assert rc == 0, why
    assert info.get("pressure_turns_unclear") and "pressure_turns" not in info and abs(info["buckling_factors"][0] / (16 / 1.2) - 1) < 5e-3



REFUSED = {  # name: (case, word of the reason, deck text and node positions -> deck text)
    "solid": ("shell_strip", "solid elements", lambda t, X: decks.edit(t, ("*MATERIAL", "*NODE\n" + "".join(f"{900001 + i}, {x}, {y}, {z}\n" for i, (x, y, z) in enumerate(((0, 0, 9), (1, 0, 9), (0, 1, 9), (0, 0, 10), (.5, 0, 9), (.5, .5, 9), (0, .5, 9), (0, 0, 9.5), (.5, 0, 9.5), (0, .5, 9.5)))) + "*ELEMENT, TYPE=C3D10, ELSET=BLOCK\n900001, " + ", ".join(str(900001 + i) for i in range(10)) + "\n*SOLID SECTION, ELSET=BLOCK, MATERIAL=MAT\n*MATERIAL"))),
    "large": ("shell_strip", "NLGEOM", lambda t, X: decks.edit(t, (STEP, "*STEP, NLGEOM\n"))),
    "heat": ("shell_strip", "emperature", lambda t, X: decks.edit(t, (CARDS, f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\n{min(X)}, 20\n" + CARDS))),
    "fast": ("shell_strip", "critical speed", preload("*DLOAD\nEALL, CENTRIF, 1000000, 0, 5, 1, 1, 0, 0\n", loose_end)),
    "buckled": ("shell_strip", "already buckles", lambda t, X: (lambda m, n: m + grows(f"*CLOAD\n{n}, 1, -100\n", 2, f"*CLOAD\n{n}, 1, -200\n"))(*model(t))),
    "drill": ("shell_strip", "normal", lambda t, X: loose_end(t) + f"*STEP\n*STATIC\n*CLOAD\n{min(X)}, 3, 1\n{decks.near(X, 100, 5, 2)}, 6, 5\n" + SHOW),
}


@pytest.mark.parametrize("name", REFUSED)
def test_refused_in_one_sentence(made, name):
    case, word, fn = REFUSED[name]; _, X = made(case); d = os.path.join(made.top, "no_" + name, "fea", "coarse"); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "job.inp"), "w").write(fn(open(os.path.join(made.top, case, "fea", "coarse", "job.inp")).read().replace("INPUT=../../mesh/", f"INPUT=../../../{case}/mesh/"), X))
    rc, why, _, _ = fast(d, {"fast": "modal", "buckled": "buckle"}.get(name, "static")); print(why); assert rc in (1, 3) and word in why and why.count(". ") == 0 and not os.path.exists(os.path.join(d, "job.res")), (rc, why)
