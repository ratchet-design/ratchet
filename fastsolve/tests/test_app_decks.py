"""Static decks of the app (tests/app_decks.py) on fastsolve and on CalculiX: displacement, nodal stress, principal stress,
reactions and contact results of every step; bolt forces also against the joint diagram. EDITS are decks of the app with cards it is about to write.
Usage: python tests/test_app_decks.py [--keep DIR] [case ...]     DIR keeps (and reuses) the decks and the CalculiX results"""
import argparse, json, os, re, shutil, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from app_decks import APP

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = os.path.join(HERE, "..", "build", "fastsolve.exe" if os.name == "nt" else "fastsolve")
PIXI = os.path.expanduser("~/.pixi/bin/pixi" + (".exe" if os.name == "nt" else ""))
TOL_U, TOL_S, TOL_RF = 1e-4, 1e-3, 1e-3
# Curved contact: a slave node over the line between two flat master triangles may go to either one. On five meshes this moved single nodes by up to 9e-4 (u) and 6.5e-3 (s)
# Bolted lug that lifts and is then pushed sideways: a point that touches again starts its friction there, CalculiX goes on with the slip
# from before it lifted. With increments of 1/250 the two rules end 2.7e-4 (u) and 2.1e-3 (s) apart, each within 1e-4 and 7e-4 of its own answer at 1/20
LOOSE = {"contact_curved": 10, "bolt_lug": 3}
# Solved once more to a residual near rounding: there the free rigid motion once grew in the iteration and drowned the answer, with a small residual
TIGHT = ("coupled_supports",)


def edit(t, *pairs):  # every old text -> new text, first place only
    for a, b in pairs:
        if a not in t: raise RuntimeError(f"no {a!r} in the deck")
        t = t.replace(a, b, 1)
    return t


def temps(X, fn):  # rows "node, temperature" of a field of the position
    return "".join(f"{k}, {fn(*x):.6g}\n" for k, x in X.items())


SEC = "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT"
STEP = "*STEP\n*STATIC\n"
ISO = "*ELASTIC\n200000, 0.3\n"
CARBON = "135000, 10000, 9000, 0.3, 0.28, 0.45, 5200, 4800"  # G23 on the next line
ENG = f"*ELASTIC, TYPE=ENGINEERING CONSTANTS\n{CARBON}\n3400\n"
SOFT = "*ELASTIC, TYPE=ENGINEERING CONSTANTS\n13500, 1000, 900, 0.3, 0.28, 0.45, 520, 480\n340\n"
ENG_T = f"*ELASTIC, TYPE=ENGINEERING CONSTANTS\n{CARBON}\n3400, 20\n120000, 7000, 6500, 0.32, 0.3, 0.4, 3900, 3600\n2500, 220\n"
SKEW = "*ORIENTATION, NAME=AXES, SYSTEM=RECTANGULAR\n1, 0.6, 0.2, -0.3, 1, 0.4\n"
HOOP = "*ORIENTATION, NAME=AXES, SYSTEM=CYLINDRICAL\n0, 0, 0, 0, 0, 1\n"
ON = SEC + ", ORIENTATION=AXES"
START = "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20\n"
P6 = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def turned(v, R):  # the 21 constants of *ELASTIC, TYPE=ANISO of a ply, E1 E2 E3 nu12 nu13 nu23 G12 G13 G23 in the axes of the rows of R (Jones, Mechanics of Composite Materials, ch. 2)
    E, n, G = np.array(v[:3], float), np.zeros((3, 3)), v[6:]; n[0, 1], n[0, 2], n[1, 2] = v[3:6]; S = -n / E[:, None]; S = np.diag(1 / E) + S + S.T; D = np.zeros((3, 3, 3, 3)); C = np.linalg.inv(S)
    for i in range(3):
        for j in range(3): D[i, i, j, j] = C[i, j]
    for (i, j), g in zip(P6[3:], G): D[i, j, i, j] = D[i, j, j, i] = D[j, i, i, j] = D[j, i, j, i] = g
    D = np.einsum("pi,qj,rk,sl,pqrs->ijkl", R, R, R, R, D); return [D[P6[a] + P6[b]] for b in range(6) for a in range(b + 1)]


def aniso(*rows):  # the card, from rows of 21 constants or of 21 constants and a temperature
    return "*ELASTIC, TYPE=ANISO\n" + "".join(", ".join(f"{x:.12g}" for x in r[i:i + 8]) + "\n" for r in rows for i in (0, 8, 16))


def axes(a, b):  # as *ORIENTATION, SYSTEM=RECTANGULAR
    a = np.array(a, float) / np.linalg.norm(a); b = b - a * (a @ b); b /= np.linalg.norm(b); return np.array([a, b, np.cross(a, b)])


numbers = lambda card: [float(x) for x in card.split("\n", 1)[1].replace("\n", ",").split(",") if x.strip()]
TILT = axes([0.8, -0.5, 0.4], np.array([0.3, 1, -0.7]))
OFF = aniso(turned(numbers(ENG), TILT))
OFF_SOFT = aniso(turned(numbers(SOFT), TILT))
OFF_T = aniso(*(turned(r[:9], TILT) + r[9:] for r in (numbers(ENG_T)[:10], numbers(ENG_T)[10:])))
near = lambda X, *p: min(X, key=lambda k: sum((a - b) ** 2 for a, b in zip(X[k], p)))


def chain(t, X):  # u_z of three nodes tied one to the next with an offset term, the last one also to a fixed node
    a, b, c, d = near(X, 40, 0, 8), near(X, 30, 10, 8), near(X, 20, 0, 8), near(X, 0, 5, 4)
    return edit(t, ("*BOUNDARY\n", f"*EQUATION\n3\n{a}, 3, 1.0, {b}, 3, -1.5, {b}, 2, 0.4\n3\n{b}, 3, 2.0, {c}, 3, -2.5, {c}, 1, 0.7\n*EQUATION\n2\n{c}, 3, 1.0, {d}, 3, -1.0\n*BOUNDARY\n"))


def moved_reference(t, X):  # the mean u_z of two nodes is that of a node of its own, moved by 0.05
    a, b, r = near(X, 40, 0, 8), near(X, 40, 10, 8), max(X) + 1
    return edit(t, ("*BOUNDARY\n", f"*NODE\n{r}, 0, 0, 0\n*EQUATION\n3\n{a}, 3, 0.5, {b}, 3, 0.5, {r}, 3, -1.0\n*BOUNDARY\n{r}, 1, 2\n"),
                (STEP, STEP + f"*BOUNDARY\n{r}, 3, 3, 0.05\n"))


def side(held, turn=""):  # a strip of the upper part's side face x = 4 is held: its lower edge is tied too
    return lambda t, X: edit(t, ("*BOUNDARY\n", "*NSET, NSET=SIDE\n" + "".join(f"{k}\n" for k, x in X.items() if abs(x[0] - 4) < 1e-6 and 7.999 < x[2] < 9) + turn + "*BOUNDARY\n" + held))


def ground(at, d, *pairs):  # springs to ground in direction d on the nodes with x = at, as the app writes a support with a stiffness: one *SPRING per value
    def fn(t, X):
        face, e, o = [n for n, x in X.items() if abs(x[0] - at) < 1e-6], 900000, ""
        for j, k in enumerate((120.5, 380.25)):
            ns = [n for n in face if (X[n][2] > 4) == bool(j)]; o += f"*ELEMENT, TYPE=SPRING1, ELSET=KS{j}\n" + "".join(f"{e + i}, {n}\n" for i, n in enumerate(ns)) + f"*SPRING, ELSET=KS{j}\n{d}\n{k}\n"; e += len(ns)
        return edit(t, ("*BOUNDARY\n", o + "*BOUNDARY\n"), *pairs)
    return fn


def large(fn):  # the edited deck with large deflection, each step in quarters
    return lambda t, X: fn(t, X).replace(STEP, "*STEP, NLGEOM\n*STATIC\n0.25, 1.\n").replace(" FILE\n", " FILE, FREQUENCY=1000\n")


def yielding_bolt(t, X):  # half the stiffness beyond a stretch of 0.005 mm
    k = float(re.search(r"\*SPRING, ELSET=B1\n3, 3\n(.*)", t)[1]); rows = "".join(f"{f * k:.8e}, {x}\n" for f, x in ((-0.505, -1.005), (-0.005, -0.005), (0, 0), (0.005, 0.005), (0.505, 1.005)))
    return edit(t, (f"*SPRING, ELSET=B1\n3, 3\n{k:.8e}\n", "*SPRING, ELSET=B1, NONLINEAR\n3, 3\n" + rows))


EDITS = {  # name: (case of app_decks.py, deck text and node positions -> deck text)
    "yielding_bolt": ("bolt_joint", yielding_bolt),
    # turned so little that no node slides past the rim of the hole, where the two drop it at slightly different moments
    "turned_bolt": ("bolt_joint", lambda t, X: edit(t, ("*SPRING, ELSET=B1\n3, 3\n", "*ORIENTATION, NAME=AX\n0.04, 0.08, 1, 1, 0, 0\n*SPRING, ELSET=B1, ORIENTATION=AX\n1, 1\n"))),
    "gravity": ("distributed", lambda t, X: edit(t, (ISO, ISO + "*DENSITY\n7.85e-9\n"), (STEP, STEP + "*DLOAD\nEALL, GRAV, 981000, 0.6, 0, -0.8\n"))),
    "moved_support": ("distributed", lambda t, X: edit(t, (STEP, STEP + "*BOUNDARY\nTIP, 3, 3, -0.05\n"))),
    "spring_support": ("distributed", ground(40, 3)),
    "spring_support_only": ("distributed", ground(0, 3, ("ROOT, 1, 3\n", "ROOT, 1, 2\n"))),
    "chained_equations": ("distributed", chain),
    "moved_reference": ("distributed", moved_reference),
    "temperature": ("distributed", lambda t, X: edit(t, (ISO, ISO + "*EXPANSION, ZERO=20\n1.2e-5\n"), ("*BOUNDARY\n", START + "*BOUNDARY\n"),
                                                    (STEP, STEP + "*TEMPERATURE\n" + temps(X, lambda x, y, z: 20 + 3 * x + 5 * z)))),
    "elastic_by_temperature": ("distributed", lambda t, X: edit(t, (ISO, "*ELASTIC\n210000, 0.28, 20\n150000, 0.34, 220\n*EXPANSION, ZERO=20\n1.1e-5, 20\n1.5e-5, 220\n"), ("*BOUNDARY\n", START + "*BOUNDARY\n"),
                                                               (STEP, STEP + "*TEMPERATURE\n" + temps(X, lambda x, y, z: 20 + 4 * x + 8 * y)))),
    "elastic_warm_start": ("distributed", lambda t, X: edit(t, (ISO, "*ELASTIC\n210000, 0.28, 20\n150000, 0.34, 220\n"), ("*BOUNDARY\n", START.replace(", 20", ", 140") + "*BOUNDARY\n"))),
    "ortho_no_axes": ("distributed", lambda t, X: edit(t, (ISO, ENG))),
    "ortho_stiffness": ("distributed", lambda t, X: edit(t, (ISO, "*ELASTIC, TYPE=ORTHO\n140000, 5000, 11000, 4500, 4200, 10000, 5200, 4800\n3400\n" + SKEW), (SEC, ON))),
    "ortho_rectangular": ("distributed", lambda t, X: edit(t, (ISO, ENG + SKEW), (SEC, ON))),
    "ortho_cylindrical": ("centrifugal", lambda t, X: HOOP + edit(t, (ISO, ENG), (SEC, ON))),
    "ortho_expansion": ("distributed", lambda t, X: edit(t, (ISO, ENG + "*EXPANSION, TYPE=ORTHO, ZERO=20\n1e-6, 3e-5, 4e-5\n" + SKEW), (SEC, ON), ("*BOUNDARY\n", START + "*BOUNDARY\n"),
                                                        (STEP, STEP + "*TEMPERATURE\n" + temps(X, lambda x, y, z: 20 + 2 * x)))),
    "ortho_by_temperature": ("centrifugal", lambda t, X: HOOP + edit(t, (ISO, ENG_T + "*EXPANSION, TYPE=ORTHO, ZERO=20\n1e-6, 3e-5, 4e-5\n"), (SEC, ON), ("*BOUNDARY\n", START + "*BOUNDARY\n"),
                                                             (STEP, STEP + "*TEMPERATURE\n" + temps(X, lambda x, y, z: 20 + 4 * x + 3 * y)))),
    "aniso": ("distributed", lambda t, X: edit(t, (ISO, OFF + SKEW), (SEC, ON))),
    "aniso_by_temperature": ("centrifugal", lambda t, X: HOOP + edit(t, (ISO, OFF_T + "*EXPANSION, TYPE=ORTHO, ZERO=20\n1e-6, 3e-5, 4e-5\n"), (SEC, ON), ("*BOUNDARY\n", START + "*BOUNDARY\n"),
                                                             (STEP, STEP + "*TEMPERATURE\n" + temps(X, lambda x, y, z: 20 + 4 * x + 3 * y)))),
    "large_aniso": ("distributed", large(lambda t, X: edit(t, (ISO, OFF_SOFT + SKEW), (SEC, ON)))),
    "large_spin_aniso": ("centrifugal", large(lambda t, X: HOOP + edit(t, (ISO, OFF), (SEC, ON), ("CENTRIF, 9000000", "CENTRIF, 200000000")))),
    "large_ortho_by_temperature": ("distributed", large(lambda t, X: edit(t, (ISO, ENG_T), ("*BOUNDARY\n", START.replace(", 20", ", 140") + "*BOUNDARY\n")))),
    "large_ortho": ("distributed", large(lambda t, X: edit(t, (ISO, SOFT + SKEW), (SEC, ON)))),
    "large_spin": ("centrifugal", large(lambda t, X: edit(t, ("CENTRIF, 9000000", "CENTRIF, 450000000")))),
    "large_spin_ortho": ("centrifugal", large(lambda t, X: HOOP + edit(t, (ISO, ENG), (SEC, ON), ("CENTRIF, 9000000", "CENTRIF, 200000000")))),
    "large_by_temperature": ("distributed", large(lambda t, X: edit(t, (ISO, "*ELASTIC\n21000, 0.28, 20\n15000, 0.34, 220\n"), ("*BOUNDARY\n", START.replace(", 20", ", 140") + "*BOUNDARY\n")))),
    "two_materials": ("tie", lambda t, X: edit(t, ("*ELASTIC\n70000, 0.33\n", ENG + SKEW), ("ELSET=UPPER, MATERIAL=MAT_UPPER", "ELSET=UPPER, MATERIAL=MAT_UPPER, ORIENTATION=AXES"))),
    "tie_beside_support": ("tie", side("SIDE, 1, 3\n")),
    "tie_beside_turned_support": ("tie", side("SIDE, 1, 1\n", "*TRANSFORM, NSET=SIDE, TYPE=C\n0, 0, 0, 0, 0, 1\n")),
}
KB, KC = 200000 * np.pi / 4 * (0.9 * 5) ** 2 / 20, 200000 * np.pi * (10 ** 2 - 5.5 ** 2) / 4 / 20  # stiffness of the bolt and of the two sleeves
KNOWN = {"bolt_joint": [2500, 2500 + 2000 * KB / (KB + KC)]}  # bolt force per step from the joint diagram (VDI 2230; Shigley ch. 8), within 1 %
# Sliding with friction depends on the load increments: at the app's own both solvers still move by up to 1.4e-3 when the increment is halved. These cases run in steps of 0.05
# bolt_plates since the friction spring is 0.1 (12-24): with the whole load at once the two are 2.5e-4 (u) apart, because fastsolve cuts the step and CalculiX does not. Against
# its own answer in steps of 0.01 CalculiX is then 3.5e-4 off and fastsolve 1.1e-4. In steps of 0.1 to 0.01 the two agree within 6e-6 (u), 2.6e-5 (s) and 1.7e-4 (p, gap)
FINE, INC = ("bolt_lug", "bolt_plates"), (r"\*STATIC\n[\d.]+, 1\., [^,\n]+, [\d.]+\n", "*STATIC\n0.05, 1., 1e-5, 0.05\n")
# a deck of the app with a card fastsolve has no answer for: exit code 3 and a reason that names the card
REFUSED = {"*ELASTIC, TYPE=TRACTION": [(ISO, "*ELASTIC, TYPE=TRACTION\n1, 1, 1\n")], "*CREEP": [(ISO, ISO + "*CREEP\n1e-10, 5, 0\n")],
           "*NODAL THICKNESS": [("*BOUNDARY\n", "*NODAL THICKNESS\n1, 2\n*BOUNDARY\n")], "BX": [(STEP, STEP + "*DLOAD\nEALL, BX, 1\n")], "*DYNAMIC": [("*STATIC\n", "*DYNAMIC\n")],
           "*SHELL SECTION": [(SEC, "*SHELL SECTION, ELSET=EALL, MATERIAL=MAT\n2")],
           "shell elements": [("*BOUNDARY\n", "*ELEMENT, TYPE=S6, ELSET=SHELL\n900001, 1, 2, 3, 4, 5, 6\n*SHELL SECTION, ELSET=SHELL, MATERIAL=MAT\n2\n*BOUNDARY\n")], "*CLOAD, SECTOR=2": [("*CLOAD, OP=NEW", "*CLOAD, OP=NEW, SECTOR=2")]}


def edited(top, name):  # writes <top>/<name>/fea/coarse/job.inp from the deck of its case
    base, fn = EDITS[name]; src, out = (os.path.join(top, n, "fea", "coarse") for n in (base, name)); mesh = os.path.join(top, base, "mesh", "part-coarse.inp"); X = {}
    for l in open(mesh).read().split("*NODE\n", 1)[1].split("*", 1)[0].splitlines(): k, *x = l.split(","); X[int(k)] = [float(v) for v in x]
    os.makedirs(out, exist_ok=True); t = open(os.path.join(src, "job.inp")).read().replace("*INCLUDE, INPUT=../../mesh/", f"*INCLUDE, INPUT=../../../{base}/mesh/")
    if "NALL" in (new := fn(t, X)): new = edit(new, ("*MATERIAL", "*NSET, NSET=NALL, GENERATE\n%d, %d\n*MATERIAL" % (min(X), max(X))))
    old = os.path.join(out, "job.inp")
    if not os.path.exists(old) or open(old).read() != new:
        open(old, "w").write(new)


def finer(d):  # the steps of the deck in d in small increments
    p = os.path.join(d, "job.inp"); t = open(p).read()
    new, n = re.subn(*INC, t)
    if not n: raise RuntimeError("no *STATIC card with increments in the deck")
    if new != t: open(p, "w").write(new)


def ccx_exe():
    p = os.environ.get("CCX") or os.path.join(APP, ".pixi", "envs", "default", *(("Library", "bin", "ccx.exe") if os.name == "nt" else ("bin", "ccx")))
    e = os.path.dirname(os.path.dirname(p)); root = os.path.dirname(e) if os.path.basename(e) == "Library" else e
    return p, dict(os.environ, OMP_NUM_THREADS="2", PATH=os.pathsep.join([os.path.join(e, "bin"), os.path.join(e, "mingw-w64", "bin"), os.path.join(root, "Scripts"), os.environ.get("PATH", "")]))


# Motion: between its result times the app asks for every second time step, and right after a sudden load there is hardly any stress to divide by.
# So a time between counts against the largest value of the whole run, a result time against its own. In the first ten time steps the two
# solvers start the motion differently: 2.3e-3 (s) apart, both 3e-2 to 1.2e-1 of the frame away from the answer at 1/64 of the time step, and
# with 1/16 of it they agree within 3e-4 of the frame
EARLY = 3


def over_time(d, ref):  # {frame: {quantity: what its difference is divided by}} of the times that are no result times
    p = os.path.join(d, "frames.json"); t = open(os.path.join(d, "job.inp")).read(); m = re.search(r"\*TIME POINTS[^\n]*\n((?:[\d.eE+-]+\n)+)", t)
    if "*DYNAMIC" not in t or not os.path.exists(p): return {}
    at = [float(x) for x in m[1].split()]; n = len(ref["DISP"]); at = [0.0] * (n - len(at)) + at; dt = float(re.search(r"\*DYNAMIC[^\n]*\n([^\n]+)", t)[1].split(",")[3])
    top = {k: max(abs(v).max() for _, v in ref[b]) for k, b in (("u", "DISP"), ("s", "STRESS"))}
    return {s: {k: x * (EARLY if at[s] < 9.5 * dt else 1) for k, x in top.items()} for s in range(n) if s not in json.load(open(p))}


def reference_deck(txt):  # the same deck with the nodal forces and the contact fields in job.frd too, and exact buckling factors: with its own accuracy (0.01) and number of vectors CalculiX leaves out one of two that lie close together
    txt = re.sub(r"(?m)^(\*BUCKLE\n)(\d+)(?:, *[^,\n]+)?$", lambda m: f"{m[1]}{m[2]}, 1e-8, {max(150, 10 * int(m[2]))}, 3000", txt)
    txt = re.sub(r"(\*NODE FILE[^\n]*\n)U\n", r"\1U, RF\n", txt)
    return re.sub(r"(\*EL FILE[^\n]*\nS\n)", r"\1*CONTACT FILE, FREQUENCY=1000\nCDIS, CSTR\n", txt) if "*CONTACT PAIR" in txt else txt


def read_frd(path):  # {block name: [(ids, values) per step]}
    out, cur, ids, val = {}, None, [], []
    for l in open(path, encoding="latin-1"):
        k = l[:3]
        if k == " -4": cur = l[5:13].strip(); nc = int(l[13:18]); ids, val = [], []
        elif k == " -1" and cur: ids.append(int(l[3:13])); val.append([float(l[13 + 12 * i:25 + 12 * i]) for i in range((len(l.rstrip()) - 13) // 12)])
        elif k == " -3" and cur: out.setdefault(cur, []).append((np.array(ids), np.array(val))); cur = None
    return out


def principal(s):  # ascending, as app/viz.principal_stresses
    m = np.empty((len(s), 3, 3)); m[:, 0, 0], m[:, 1, 1], m[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
    m[:, 0, 1] = m[:, 1, 0] = s[:, 3]; m[:, 1, 2] = m[:, 2, 1] = s[:, 4]; m[:, 0, 2] = m[:, 2, 0] = s[:, 5]
    return np.linalg.eigvalsh(m)


def read_res(path):  # {(field, step, index): {node: values}} of a result file (app/CONTRACT.md); a contact field over time has its time as a fourth part of the key
    b = open(path, "rb").read(); magic, ver, _, n = struct.unpack_from("<8sIIQ", b, 0); at = 24
    if (magic, ver) != (b"SOLVRES1", 1): raise RuntimeError(f"{path}: {magic} version {ver}")
    head = np.frombuffer(b, "<i8", n, at); at += 8 * n; out = {}
    while True:
        ln, step, index, nc, where, size, value, cnt = struct.unpack_from("<6IdQ", b, at); at += 40; name = b[at:at + ln].decode(); at += ln
        if name == "end":
            if cnt or at != len(b): raise RuntimeError(f"{path}: bytes after the end record")
            return out
        ids = head
        if where == 1: ids = np.frombuffer(b, "<i8", cnt, at); at += 8 * cnt
        v = np.frombuffer(b, "<f4" if size == 4 else "<f8", cnt * nc, at).reshape(cnt, nc).astype(float); at += size * cnt * nc
        out.setdefault((name, step, index) + (value,) * (value != 0 and name.startswith("contact_")), {}).update(zip(ids.tolist(), v))


def refs(d):  # {name of a CalculiX run: its deck}. ccx 2.24 loses a CENTRIF load when a later step turns the same elements about another axis: one run per step (each has all its loads, OP=NEW)
    t = reference_deck(open(os.path.join(d, "job.inp")).read()); model, *steps = re.split(r"(?=^\*STEP)", t, flags=re.M)
    return {f"ref{i + 1}": model + s for i, s in enumerate(steps)} if "CENTRIF" in t and len(steps) > 1 and "*FREQUENCY" not in t else {"ref": t}


def solve_ccx(d):
    p, env = ccx_exe()
    for name, t in refs(d).items():
        inp, frd = (os.path.join(d, name + e) for e in (".inp", ".frd"))
        if os.path.exists(frd) and open(inp).read() == t: continue
        open(inp, "w").write(t); r = subprocess.run([p, name], cwd=d, env=env, capture_output=True, text=True)
        if r.returncode or not os.path.exists(frd): raise RuntimeError("ccx: " + r.stdout[-800:] + r.stderr[-400:])


def solve_fast(d, fields, *args, **env):  # as the app calls it; (exit code, reason or None)
    json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "analysis": "static", "must": ["displacement", "stress"], "want": fields, "threads": 4}, open(os.path.join(d, "job.json"), "w"))
    r = subprocess.run([FAST, *args, "--job", "job.json", "--json", "fs.json"], cwd=d, env={**os.environ, **env}, capture_output=True, text=True)
    return r.returncode, ([l[8:] for l in r.stdout.splitlines() if l.startswith("@reason ")] or [None])[-1]


def compare(d, *args, **env):  # {quantity: largest difference / largest value} over the steps, or the result times of a run over time
    ref = {}; [ref.setdefault(k, []).extend(v) for n in refs(d) for k, v in read_frd(os.path.join(d, n + ".frd")).items()]; rc, why = solve_fast(d, ["principal_stress", "reactions", "contact_pressure", "contact_gap", "contact_force"], *args, **env)
    if rc: raise RuntimeError(f"exit code {rc}: {why}")
    R = read_res(os.path.join(d, "job.res")); at = sorted(k[1:] for k in R if k[0] == "displacement"); ns = len(at); out = {}; put = lambda k, x: out.__setitem__(k, max(out.get(k, 0.0), float(x)))
    if ns != len(ref["DISP"]): raise RuntimeError(f"{ns} results, CalculiX has {len(ref['DISP'])}")
    def diff(name, s, ids, v, all_rows=True):  # a node without a row: 0 for reactions, else an error unless CalculiX has 0 there
        t = R[(name, *at[s])]; return max(abs((t[k] if k in t or all_rows and x.any() else 0.0) - x).max() for k, x in zip(ids.tolist(), v))
    between = over_time(d, ref)
    for s in range(ns):
        i, u = ref["DISP"][s]; put("u", diff("displacement", s, i, u) / (between[s]["u"] if s in between else abs(u).max()))
        i, v = ref["STRESS"][s]; pk = between[s]["s"] if s in between else abs(v).max(); put("s", diff("stress", s, i, v) / pk); put("ps", diff("principal_stress", s, i, principal(v)) / pk)
        i, v = ref["FORC"][s]
        if not at[s][1]: put("rf", diff("reactions", s, i, v, False) / abs(v).max())  # in motion CalculiX's RF is the force of the elements alone, ours has inertia and damping in it; the app reads none there
        if "CONTACT" in ref:  # COPEN CSLIP1 CSLIP2 CPRESS CSHEAR1 CSHEAR2
            i, v = ref["CONTACT"][s]; on = v[:, 3] > 0; pairs = [k[2] for k in R if k[:2] == ("contact_pressure", s + 1)]
            P, G = ({k: x for p in pairs for k, x in R[name, s + 1, p].items()} for name in ("contact_pressure", "contact_gap"))
            put("p", max(abs(P[k][0] - x[3]) for k, x in zip(i[on].tolist(), v[on])) / v[:, 3].max()); put("gap", max(abs(G[k][0] - x[0]) for k, x in zip(i[on].tolist(), v[on])) / abs(v[on, 0]).max())
    if force := KNOWN.get(os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(d))))):
        n = int(re.search(r"TYPE=SPRING[A2].*\n *\d+, *(\d+)", open(os.path.join(d, "..", "..", "mesh", "part-coarse.inp")).read())[1])
        for s, F in enumerate(force): put("bolt", abs(np.linalg.norm(R["reactions", s + 1, 0][n]) / F - 1))
    return out


def refused(d):  # {} when every deck of REFUSED is turned down in the right way
    t = open(os.path.join(d, "job.inp")).read(); w = os.path.join(d, "..", "refused"); os.makedirs(w, exist_ok=True)
    for card, pairs in REFUSED.items():
        open(os.path.join(w, "job.inp"), "w").write(edit(t, *pairs)); rc, why = solve_fast(w, [])
        if rc != 3 or card not in (why or ""): raise RuntimeError(f"{card}: exit code {rc}, reason {why}")
    return {}


def warm(d):  # the two loads in the other order, started from the first solution and solved close to rounding, against a cold start: {quantity: largest difference / largest value}
    model, a, b = re.split(r"(?=^\*STEP)", open(os.path.join(d, "job.inp")).read(), flags=re.M); open(os.path.join(d, "swap.inp"), "w").write(model + b.rstrip() + "\n" + a); out = []
    for w, args in (("cold", ["swap.inp"]), ("warm", ["job.inp", "--warm-deck", "swap.inp"])):
        r = subprocess.run([FAST, *args, "--tol", "1e-11", "--json", w + ".json", "--write-u", w + ".u", "--write-vm", w + ".vm"], cwd=d, capture_output=True, text=True)
        if r.returncode: raise RuntimeError(f"{w} start: {r.stderr[-300:]}")
        out.append([np.fromfile(os.path.join(d, w + e)) for e in (".u", ".vm")])
    if not json.load(open(os.path.join(d, "warm.json")))["warm_iters"]: raise RuntimeError("the warm start did not iterate")
    return {k: float(abs(x - y).max() / abs(x).max()) for k, x, y in zip(("warm u", "warm s"), *out)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keep"); ap.add_argument("cases", nargs="*"); o = ap.parse_args()
    top = o.keep or tempfile.mkdtemp(prefix="fs-app-"); fea = lambda n: os.path.join(top, n, "fea", "coarse"); bad = 0
    names = o.cases or re.findall(r'^    "(\w+)": (?:app_|plates_)?case\(', open(os.path.join(HERE, "app_decks.py")).read(), re.M) + [*EDITS, "refused"]
    todo = [n for n in dict.fromkeys("force" if n == "refused" else EDITS.get(n, (n,))[0] for n in names) if not os.path.exists(os.path.join(fea(n), "job.inp"))]
    if todo:
        r = subprocess.run([PIXI, "run", "--frozen", "python", os.path.join(HERE, "app_decks.py"), top, *todo], cwd=APP, capture_output=True, text=True)
        if r.returncode: sys.exit(r.stdout[-3000:] + r.stderr[-1000:])
    def one(n):
        try:
            if n == "refused": return n, refused(fea("force"))
            if n in EDITS: edited(top, n)
            if n in FINE: finer(fea(n))
            solve_ccx(fea(n)); r = compare(fea(n))
            for k, v in (compare(fea(n), "--tol", "1e-11") if n in TIGHT else {}).items(): r[k] = max(r[k], v)
            if n in TIGHT: r.update(warm(fea(n)))
            if n in TIGHT:  # the same with the fault let in (FS_CG_RIGID=0): the look at the end has to mend it or stop it, never a wrong result
                rc, why = solve_fast(fea(n), [], "--tol", "1e-11", FS_CG_RIGID="0")
                if rc and "balance of forces" not in (why or ""): raise RuntimeError(f"exit code {rc} for another reason: {why}")
                for k, v in ({} if rc else compare(fea(n), "--tol", "1e-11", FS_CG_RIGID="0")).items(): r[k] = max(r[k], v)
            return n, r
        except Exception as ex: return n, ex
    with ThreadPoolExecutor(2) as ex:
        for n, r in ex.map(one, names):
            if isinstance(r, Exception): bad += 1; print(f"FAIL {n}: {type(r).__name__} {r}", flush=True); continue
            x = LOOSE.get(n, 1); ok = not r or r["u"] <= x * TOL_U and all(r[k] <= x * TOL_S for k in ("s", "ps")) and r.get("rf", 0) <= TOL_RF and r.get("p", 0) <= x * TOL_S and r.get("gap", 0) <= x * TOL_S and r.get("bolt", 0) <= 0.01 and r.get("warm u", 0) <= TOL_U and r.get("warm s", 0) <= TOL_S; bad += not ok
            print(("ok   " if ok else "FAIL ") + f"{n}: " + "  ".join(f"{k} {v:.1e}" for k, v in r.items()), flush=True)
    if not o.keep: shutil.rmtree(top, ignore_errors=True)
    sys.exit(bad > 0)


if __name__ == "__main__": main()
