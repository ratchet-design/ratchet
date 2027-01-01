"""Rubber and direction- or temperature-dependent stiffness, where the app's reference cases do not look: thin bonded
rubber, and natural frequencies and buckling with these materials."""
import json, math, os, subprocess

import numpy as np
import pytest

import test_app_decks as decks
import test_buckle
from test_am_build import von_mises
from test_modal import fmt_ids, make_c3d10_block, run_fastsolve
from test_prestressed_modes import ccx_hz, near

LIN, PER = "*STEP", "*STEP, PERTURBATION"


def deck(mat, steps, mesh, bc, before="", axes=""):
    ids = lambda f: fmt_ids(mesh["nset_face"](f))
    sets = "".join(f"*NSET, NSET={f.upper()}\n{ids(f)}" for f in ("xmin", "xmax", "zmin", "zmax"))
    n = len(mesh["nodes_str"].strip().splitlines())
    return (f"*NODE\n{mesh['nodes_str']}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{mesh['elems_str']}{sets}*NSET, NSET=NALL, GENERATE\n1, {n}\n"
            f"*MATERIAL, NAME=S\n{mat}*DENSITY\n7.85e-9\n{axes}*SOLID SECTION, ELSET=EALL, MATERIAL=S{', ORIENTATION=AXES' if axes else ''}\n"
            f"{before}*BOUNDARY\n{bc}{steps}")


def solve(text):
    r, _ = run_fastsolve(text)
    assert r.returncode == 0, r.stderr[-800:] + r.stdout[-400:]
    return json.loads(r.stdout)


# --- rubber ---------------------------------------------------------------------------------------------------------------
def test_thin_bonded_rubber(tmp_path):
    """A strip 40 wide and 5 thick between steel plates, K/G = 1000, pressed by 2 %: it can only bulge at the sides. Stiffness 64.8,
    where meshes up to 96 x 24 with one pressure per element (from below) and with pressures at the corners (from above) meet; the estimate of
    A. N. Gent, 1/E = 1/(4 G (1 + S^2)) + 1/K with S = 4, gives 63.7. Plain elements lock here, and a solve that sees the bulk modulus stalls.
    (From about 10 % on, the free edge folds over at the plates: the tangent has negative eigenvalues, no test for a solver.)"""
    m, t, w, squeeze = make_c3d10_block(16, 1, 4, 20.0, 1.0, 5.0), 5.0, 20.0, 0.02
    text = deck("*HYPERELASTIC, NEO HOOKE\n0.5, 0.002\n", f"*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.\n*BOUNDARY\nZMAX, 3, 3, {-squeeze * t}\n"
                "*NODE FILE\nU, RF\n*EL FILE\nS\n*END STEP\n", m, "NALL, 2, 2\nZMIN, 1, 3\nXMIN, 1, 1\nZMAX, 1, 1\n")
    (tmp_path / "job.inp").write_text(text)
    assert decks.solve_fast(tmp_path, ["reactions"]) == (0, None)
    R, info = decks.read_res(tmp_path / "job.res"), json.loads((tmp_path / "fs.json").read_text())
    force = -sum(R["reactions", 1, 0][n][2] for n in m["nset_face"]("zmax") if n in R["reactions", 1, 0])
    assert force / w / squeeze == pytest.approx(64.8, rel=0.03)
    assert info["iters"] < 1000 and info["newton_iters"] < 10, (info["iters"], info["newton_iters"]) # 201 and 6; without pressure unknowns 2739 and 10


def test_bent_rubber_bar(tmp_path):
    """A bar 10 x 10 x 200 of rubber with K/G = 1000 and two elements over its height, bent by a small force at its end: 0.264 mm,
    where finer meshes meet (the beam formula gives 0.267 without the hold of the clamped end on the cross contraction), and M/W at the
    surface in the middle. One pressure per element bends it 4 % too far here, on a free mesh 8 %."""
    m, (l, h, f), (G, K) = make_c3d10_block(20, 2, 2, 200.0, 10.0, 10.0), (200.0, 10.0, 1e-4), (0.4, 400.0)
    ends = m["nset_face"]("xmax")
    (tmp_path / "job.inp").write_text(deck(f"*HYPERELASTIC, NEO HOOKE\n{G / 2}, {2 / K}\n", f"*STEP, NLGEOM, INC=100\n*STATIC\n1., 1.\n*CLOAD\nXMAX, 3, {f / len(ends)}\n"
                                           "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n", m, "XMIN, 1, 3\n"))
    assert decks.solve_fast(tmp_path, []) == (0, None)
    R = decks.read_res(tmp_path / "job.res"); xyz = {int(n): np.array([float(x) for x in r]) for n, *r in (t.split(",") for t in m["nodes_str"].split("\n") if t.strip())}
    tip = np.mean([R["displacement", 1, 0][n][2] for n in ends]); mid = [R["stress", 1, 0][n][0] for n, x in xyz.items() if abs(x[0] - l / 2) < 1e-6 and abs(x[2] - xyz[m["nset_face"]("zmin")[0]][2]) < 1e-6]
    assert tip == pytest.approx(0.264, rel=0.02)
    assert mid and np.mean(mid) == pytest.approx(f * l / 2 / (h ** 3 / 6), rel=0.03)


# --- natural frequencies and buckling ----------------------------------------------------------------------------------------
BEAM = make_c3d10_block(10, 2, 2, 100.0, 12.0, 8.0)
WARM = "*ELASTIC\n210000, 0.28, 20\n150000, 0.34, 220\n"
HEAT = "*ELASTIC\n200000, 0.3\n*EXPANSION, ZERO=20\n1.2e-5\n"
START = "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, %g\n"
SPIN = f"*DLOAD\nEALL, CENTRIF, {4000 ** 2}, 0., 0., 0., 0., 0., 1.\n"
HELD, ENDS = "XMIN, 1, 3\n", "XMIN, 1, 3\nXMAX, 1, 3\n"
# (steps of 0.05: CalculiX lets a larger step with NLGEOM end with 5e-3 of the frequency still open)
modes = lambda st=LIN: f"{st}\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
static = lambda load, st=LIN: f"{st}\n*STATIC\n0.05, 1., 1e-6, 0.05\n{load}*NODE FILE\nU\n*END STEP\n"
push = lambda f: f"*CLOAD\nXMAX, 1, {f / len(BEAM['nset_face']('xmax'))}\n"
buckle = lambda load, st=LIN: f"{st}\n*BUCKLE\n4\n{load}*NODE FILE\nU\n*END STEP\n"
YIELDING, NLG = "*ELASTIC\n210000, 0.3\n*PLASTIC\n200., 0.\n1200., 0.05\n", "*STEP, NLGEOM, INC=200" # a pull of 25000 N yields all of BEAM
RUBBER = lambda d1: f"*HYPERELASTIC, MOONEY-RIVLIN\n0.4, 0.1, {d1}\n" # shear modulus 1 MPa

MODES = {
    "ortho": deck(decks.ENG, modes(), BEAM, HELD, axes=decks.SKEW),
    "ortho_pulled": deck(decks.ENG, static(push(30000)) + modes(PER), BEAM, HELD, axes=decks.SKEW),
    "ortho_spin": deck(decks.ENG, static(SPIN, "*STEP, NLGEOM") + modes(PER), BEAM, HELD, axes=decks.SKEW),
    "warm": deck(WARM, modes(), BEAM, HELD, START % 140),
    "aniso": deck(decks.OFF, modes(), BEAM, HELD, axes=decks.SKEW),
    "aniso_pulled": deck(decks.OFF, static(push(30000)) + modes(PER), BEAM, HELD, axes=decks.SKEW),
    "aniso_spin": deck(decks.OFF, static(SPIN, "*STEP, NLGEOM") + modes(PER), BEAM, HELD, axes=decks.SKEW),
    "aniso_warm": deck(decks.OFF_T, modes(), BEAM, HELD, START % 140, decks.HOOP),
    "ortho_warm_pulled": deck(decks.ENG_T, static(push(30000), "*STEP, NLGEOM") + modes(PER), BEAM, HELD, START % 140, decks.SKEW),
    "heated": deck(HEAT, static("*TEMPERATURE\nNALL, 120\n") + modes(PER), BEAM, ENDS, START % 20),
    "yielded": deck(YIELDING, static(push(25000), NLG) + modes(PER), BEAM, HELD),
    "rubber_pulled": deck(RUBBER(0.1), static(push(40), NLG) + modes(PER), BEAM, HELD),
}
FACTORS = {
    "ortho": deck(decks.ENG, buckle(push(-1000)), BEAM, HELD, axes=decks.SKEW),
    "warm": deck(WARM, buckle(push(-1000)), BEAM, HELD, START % 140),
    "aniso": deck(decks.OFF, buckle(push(-1000)), BEAM, HELD, axes=decks.SKEW),
    "ortho_warm": deck(decks.ENG_T, buckle(push(-1000)), BEAM, HELD, START % 140, decks.SKEW),
    "ortho_pulled": deck(decks.ENG, static(push(2000)) + buckle(push(-1000), PER), BEAM, HELD, axes=decks.SKEW),
    "rubber": deck(RUBBER(0.1), buckle(push(-0.001)), BEAM, HELD), # with a larger load CalculiX puts its square into the stress
}


@pytest.mark.parametrize("name", MODES)
def test_modes_match_ccx(name):
    near(solve(MODES[name])["freq_hz"], ccx_hz(MODES[name]), 2e-4)


STEEL = "*ELASTIC\n210000, 0.3\n"
bend = lambda f: f"*CLOAD\nXMAX, 3, {f / len(BEAM['nset_face']('xmax'))}\n"
SWINGS = {k: MODES[k] for k in ("ortho", "ortho_pulled", "warm", "aniso_warm", "ortho_warm_pulled", "heated")} | {
    "steel_bent": deck(STEEL, static(bend(6000), "*STEP, NLGEOM") + modes(PER), BEAM, HELD),
    "steel_bent_left_out": deck(STEEL, static(bend(6000)) + modes(), BEAM, HELD),
    "aniso_bent": deck(decks.OFF, static(bend(1500), "*STEP, NLGEOM") + modes(PER), BEAM, HELD, axes=decks.SKEW),
}


@pytest.mark.parametrize("name", SWINGS)
def test_stress_of_modes_matches_ccx(name, tmp_path):
    """What harmonic, random and shock results are made of. It follows the material's directions and temperature, and the shape the preload left."""
    text = SWINGS[name].replace("*NODE FILE\nU\n", "*NODE FILE\nU\n*EL FILE\nS\n"); (tmp_path / "job.inp").write_text(text)
    assert decks.solve_fast(tmp_path, ["mode_shape"]) == (0, None)
    got, ref = decks.read_res(tmp_path / "job.res"), decks.read_frd(test_buckle.run_ccx(text)[0]); step = max(k[1] for k in got)
    for m in range(1, 7):
        (i, u), (_, s) = ref["DISP"][m - 7], ref["STRESS"][m - 7]; U, S = (np.array([got[f, step, m][n] for n in i]) for f in ("mode_shape", "stress"))
        c = np.vdot(U, u[:, :3]) / np.vdot(U, U); e = abs(c * S - s[:, :6]).max() / abs(s).max(); print(m, e); assert e < 1e-3


@pytest.mark.parametrize("name", FACTORS)
def test_buckling_matches_ccx(name):
    _, dat, _ = test_buckle.run_ccx(FACTORS[name])
    near(solve(FACTORS[name])["buckling_factors"], test_buckle.parse_dat_factors(dat), 2e-4)


def test_nearly_incompressible_rubber_swings_and_buckles():
    """K/G = 200: CalculiX locks (its lowest frequency falls from 2.734 to 2.602 Hz with half the element size, ours from 2.609 to 2.569).
    So its finer mesh is the measure, and ours has to be nearer to it than its own on the same mesh."""
    fine = make_c3d10_block(20, 4, 4, 100.0, 12.0, 8.0)
    pull = lambda m, f: f"*CLOAD\nXMAX, 1, {f / len(m['nset_face']('xmax')):.10g}\n"
    for steps, ours, ref in ((lambda m: modes(), lambda r: r["freq_hz"], ccx_hz),
                             (lambda m: static(pull(m, 40), NLG) + modes(PER), lambda r: r["freq_hz"], ccx_hz),
                             (lambda m: buckle(pull(m, -0.001)), lambda r: r["buckling_factors"],
                              lambda t: test_buckle.parse_dat_factors(test_buckle.run_ccx(t)[1]))):
        text = lambda m: deck(RUBBER(0.01), steps(m), m, HELD)
        got, coarse, best = (np.array(x[:4]) for x in (ours(solve(text(BEAM))), ref(text(BEAM)), ref(text(fine))))
        print(got, coarse, best)
        assert np.all(np.abs(got / best - 1) < 0.02) and np.all(np.abs(got - best) < np.abs(coarse - best)), (got, coarse, best)


def test_rigid_end_of_a_pulled_beam():
    """Pulled with 312 MPa, a beam swings and twists the same whether its end is a rigid body or carries the load on its nodes: turning a
    rigid end costs nothing. Torsion rises by sqrt(1 + sigma Ip / GJ) = 0.27 %. CalculiX gives 0.21 % with the nodes, but 2.3 % with the rigid end."""
    end = "*NODE\n9001, 100, 6, 4\n9002, 100, 6, 4\n*RIGID BODY, NSET=XMAX, REF NODE=9001, ROT NODE=9002\n"
    hz = lambda load, before="": np.array(solve(deck(STEEL, static(load, "*STEP, NLGEOM") + modes(PER), BEAM, HELD, before))["freq_hz"][:6])
    rigid, nodes = hz("*CLOAD\n9001, 1, 30000\n", end) / hz("*CLOAD\n9001, 1, 1\n", end), hz(push(30000)) / hz(push(1)); print(rigid, nodes)
    assert rigid == pytest.approx(nodes, rel=1e-4) and nodes[4] == pytest.approx(1.0027, abs=1e-3)


@pytest.mark.skipif(not os.path.exists(decks.ccx_exe()[0]), reason="ccx not found")
@pytest.mark.parametrize("held, same", [("*TRANSFORM, NSET=XMAX, TYPE=C\n0, 20, 4, 100, 20, 4\n*BOUNDARY\nXMAX, 3, 3\n", "9001, 1, 1\n9002, 2, 3\n"), ("*BOUNDARY\nXMAX, 2, 2\n", "9002, 1, 1\n*EQUATION\n2\n9001, 2, 1, 9002, 3, -10\n"),
                                        ("*BOUNDARY\nXMAX, 1, 1, 0.02\n", "9001, 1, 1, 0.02\n9002, 2, 3\n"), ("*BOUNDARY\nXMAX, 2, 2\n9001, 2, 2\n9002, 1, 1\n", "9001, 2, 2\n9002, 1, 1\n9002, 3, 3\n")], ids=["along-the-axis", "sideways", "moved", "nodes-and-reference"])
def test_support_on_a_rigid_end(tmp_path, held, same):
    """A face that a remote load holds rigid also has a support on its nodes, as a bore that slides on a pin: refused before.
    CalculiX gets the same support on the body's own two nodes."""
    m = BEAM; end = "*NODE\n9001, 110, 6, 4\n9002, 110, 6, 4\n*RIGID BODY, NSET=XMAX, REF NODE=9001, ROT NODE=9002\n"
    text = deck(STEEL, "*STEP\n*STATIC\n*CLOAD\n9001, 1, 900\n9001, 2, 300\n9001, 3, 500\n9002, 1, 4000\n*NODE FILE\nU, RF\n*EL FILE\nS\n*END STEP\n", m, HELD, end)
    at = text.index("*CLOAD" if "0.02" in held else "*BOUNDARY"); put = lambda t: text[:at] + t + text[at:]
    (tmp_path / "job.inp").write_text(put(held)); (tmp_path / "ref.inp").write_text(put("*BOUNDARY\n" + same))
    assert decks.solve_fast(tmp_path, ["reactions"]) == (0, None)
    p, env = decks.ccx_exe(); r = subprocess.run([p, "ref"], cwd=tmp_path, env=env, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-600:]
    R, ref, off = decks.read_res(tmp_path / "job.res"), decks.read_frd(tmp_path / "ref.frd"), {}
    for f, name in (("displacement", "DISP"), ("stress", "STRESS")):
        i, v = ref[name][0]; off[f] = max(abs(R[f, 1, 0][k] - x).max() for k, x in zip(i.tolist(), v) if k < 9000) / abs(v[i < 9000]).max()
    root = set(m["nset_face"]("xmin")); i, v = ref["FORC"][0]; want = v[[k in root for k in i.tolist()]].sum(0); off["root"] = abs(sum(R["reactions", 1, 0][k] for k in root) - want).max() / abs(want).max()
    print(off); assert max(off.values()) < 1e-3, off


@pytest.mark.parametrize("card", ["*STEP", "*STEP, NLGEOM, INC=100"], ids=["linear", "large"])
def test_reaction_of_a_rigid_end(tmp_path, card):
    """A bar held by the two nodes of a rigid end, the other end twisted by 100,000 N mm and pushed: a remote support showed no force and no
    torque. What it carries is the load, about the held node and with the lever the load has at the end."""
    ends = "*NODE\n9001, -7, 2, 3\n9002, -7, 2, 3\n9003, 110, 6, 4\n9004, 110, 6, 4\n*RIGID BODY, NSET=XMIN, REF NODE=9001, ROT NODE=9002\n*RIGID BODY, NSET=XMAX, REF NODE=9003, ROT NODE=9004\n"
    (tmp_path / "job.inp").write_text(deck(STEEL, card + "\n*STATIC\n1., 1.\n*CLOAD\n9004, 1, 1e5\n9003, 2, 300\n9003, 1, 900\n*NODE FILE\nU, RF\n*EL FILE\nS\n*END STEP\n", BEAM, "9001, 1, 3\n9002, 1, 3\n", ends))
    assert decks.solve_fast(tmp_path, ["reactions"]) == (0, None); R = decks.read_res(tmp_path / "job.res"); F = np.array([900.0, 300, 0])
    arm = np.array([117.0, 4, 1]) + (R["displacement", 1, 0][9003] if "NLGEOM" in card else 0); M = np.cross(arm, F) + [1e5, 0, 0]
    got = [R["reactions", 1, 0][k] for k in (9001, 9002)]; print(got, F, M)
    assert abs(got[0] + F).max() < 1e-3 * 900 and abs(got[1] + M).max() < 1e-3 * 1e5


@pytest.mark.parametrize("law", [STEEL, STEEL + "*PLASTIC\n2000., 0.\n3000., 0.05\n"], ids=["linear", "iterated"])
def test_reaction_of_a_rigid_end_in_equations(tmp_path, law):
    """The same support written as u = u_ref + turn x r, as the app does where a step iterates with small strains. No element touches the held
    nodes: force and torque there were 0."""
    at = {int(n): np.array([float(x) for x in r]) for n, *r in (l.split(",") for l in BEAM["nodes_str"].splitlines())}; c = np.array([-7.0, 2, 3]); rows = ""
    for n in BEAM["nset_face"]("xmin"):
        r = at[n] - c
        for j in range(3):
            k, i = (j + 1) % 3, (j + 2) % 3; t = [(n, j, 1.0), (9001, j, -1.0)] + [(9002, d, v) for d, v in ((k, -r[i]), (i, r[k])) if v]
            rows += f"*EQUATION\n{len(t)}\n" + ", ".join(f"{a}, {d + 1}, {v:.9g}" for a, d, v in t) + "\n"
    ends = "*NODE\n9001, -7, 2, 3\n9002, -7, 2, 3\n9003, 110, 6, 4\n9004, 110, 6, 4\n*RIGID BODY, NSET=XMAX, REF NODE=9003, ROT NODE=9004\n" + rows; F = np.array([900.0, 300, 0]); M = np.cross([117.0, 4, 1], F) + [1e5, 0, 0]
    (tmp_path / "job.inp").write_text(deck(law, "*STEP\n*STATIC\n1., 1.\n*CLOAD\n9004, 1, 1e5\n9003, 2, 300\n9003, 1, 900\n*NODE FILE\nU, RF\n*EL FILE\nS\n*END STEP\n", BEAM, "9001, 1, 3\n9002, 1, 3\n", ends))
    assert decks.solve_fast(tmp_path, ["reactions"]) == (0, None); R = decks.read_res(tmp_path / "job.res")["reactions", 1, 0]; print(R[9001], R[9002], F, M)
    assert abs(R[9001] + F).max() < 1e-3 * 900 and abs(R[9002] + M).max() < 1e-3 * 1e5


@pytest.mark.skipif(not os.path.exists(decks.ccx_exe()[0]), reason="ccx not found")
@pytest.mark.parametrize("card", ["*STEP", "*STEP, NLGEOM, INC=100"], ids=["linear", "large"])
def test_reaction_of_a_rigid_end_with_loads_on_it(tmp_path, card):
    """Own weight and forces on the held face itself, which the forces of its nodes hold too. The value at the two held nodes has the meaning it
    has in CalculiX (the support alone, or with those loads), because the app reads both solvers in one way."""
    face = BEAM["nset_face"]("xmin"); at = {int(n): np.array([float(x) for x in r]) for n, *r in (l.split(",") for l in BEAM["nodes_str"].splitlines())}; c = np.array([-7.0, 2, 3])
    ends = "*NODE\n9001, -7, 2, 3\n9002, -7, 2, 3\n*RIGID BODY, NSET=XMIN, REF NODE=9001, ROT NODE=9002\n*NSET, NSET=ENDS\n9001, 9002\n"; g = 1e7; W = np.array([0, 0, -7.85e-9 * g * 100 * 12 * 8]); own = np.array([0.0, 40, 0])
    (tmp_path / "job.inp").write_text(deck(STEEL, card + f"\n*STATIC\n1., 1.\n*DLOAD\nEALL, GRAV, {g}, 0., 0., -1.\n*CLOAD\nXMIN, 2, 40\n*NODE FILE\nU, RF\n*NODE PRINT, NSET=ENDS\nRF\n*EL FILE\nS\n*END STEP\n", BEAM, "9001, 1, 3\n9002, 1, 3\n", ends))
    assert decks.solve_fast(tmp_path, ["reactions"]) == (0, None); R = decks.read_res(tmp_path / "job.res")["reactions", 1, 0]; got = np.array([R[9001], R[9002]])
    p, env = decks.ccx_exe(); r = subprocess.run([p, "job"], cwd=tmp_path, env=env, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-600:]
    v = {r[0]: [float(x) for x in r[1:]] for r in (l.split() for l in (tmp_path / "job.dat").read_text().splitlines()) if len(r) == 4 and r[0] in ("9001", "9002")}; want = np.array([v["9001"], v["9002"]]) # no element uses them: no row in job.frd
    F = W + len(face) * own; M = np.cross([57.0, 4, 1], W) + sum(np.cross(at[n] - c, own) for n in face); print("fastsolve", got, "CalculiX", want, "support", -F, -M) # M: before the bar bends
    assert abs(got - want).max(1) == pytest.approx([0, 0], abs=1e-3 * abs(M).max()) and abs(got[0] - want[0]).max() < 1e-3 * abs(F).max()


@pytest.mark.skipif(not os.path.exists(decks.ccx_exe()[0]), reason="ccx not found")
@pytest.mark.parametrize("first", [True, False], ids=["node first", "node last"])
def test_force_at_a_loaded_node_that_only_equations_use(tmp_path, first):
    """A load on a node that moves with the average of a face, held by nothing: CalculiX prints the load there, and 0 where the node is the first term
    of its equations. We printed the load in both cases, so the averaging nodes of a bolt showed a support force."""
    face = BEAM["nset_face"]("xmax"); rows = ""
    for j in (1, 2, 3):
        t = [(n, j, -1 / len(face)) for n in face]; t = [(9003, j, 1.0)] + t if first else t + [(9003, j, 1.0)]
        rows += f"*EQUATION\n{len(t)}\n" + "".join(", ".join(f"{a}, {d}, {v:.12g}" for a, d, v in t[i:i + 4]) + "\n" for i in range(0, len(t), 4))
    (tmp_path / "job.inp").write_text(deck(STEEL, "*STEP\n*STATIC\n1., 1.\n*CLOAD\n9003, 1, 900\n9003, 2, 300\n*NODE FILE\nU, RF\n*NODE PRINT, NSET=END\nRF\n*EL FILE\nS\n*END STEP\n", BEAM, HELD, "*NODE\n9003, 110, 6, 4\n*NSET, NSET=END\n9003\n" + rows))
    assert decks.solve_fast(tmp_path, ["reactions"]) == (0, None); got = np.array(decks.read_res(tmp_path / "job.res")["reactions", 1, 0][9003])
    p, env = decks.ccx_exe(); r = subprocess.run([p, "job"], cwd=tmp_path, env=env, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-600:]
    want = np.array([[float(x) for x in l.split()[1:]] for l in (tmp_path / "job.dat").read_text().splitlines() if l.split()[:1] == ["9003"]][-1]); print(got, want)
    assert abs(want - (0 if first else np.array([900, 300, 0]))).max() < 0.1 and abs(got - want).max() < 5e-3 * 900


def test_moment_at_the_held_turns_of_a_rigid_end_after_a_preload(tmp_path):
    """A guided end, pushed sideways: its turns about x and z are held, the one about y is free. A small push upwards then turns it, and the moment the
    guide already carries turns with it. Reference: the small push up and down as part of the large step itself."""
    ends = "*NODE\n9001, 110, 6, 4\n9002, 110, 6, 4\n*RIGID BODY, NSET=XMAX, REF NODE=9001, ROT NODE=9002\n"; out = "*NODE FILE\nU, RF\n*EL FILE\nS\n*END STEP\n"
    def moment(up, after=""):
        (tmp_path / "job.inp").write_text(deck(STEEL, f"*STEP, NLGEOM, INC=100\n*STATIC\n1., 1.\n*CLOAD\n9001, 2, 3000\n9001, 3, {up}\n" + out + after, BEAM, HELD + "9002, 1, 1\n9002, 3, 3\n", ends))
        assert decks.solve_fast(tmp_path, ["reactions"]) == (0, None); return decks.read_res(tmp_path / "job.res")["reactions", 2 if after else 1, 0][9002]
    got = moment(0, "*STEP, PERTURBATION\n*STATIC\n*CLOAD, OP=NEW\n9001, 3, 100\n" + out); want = (moment(100) - moment(-100)) / 2; print(got, want)
    assert abs(want[0]) > 100 and abs(got - want).max() < 2e-3 * abs(want).max()


def test_supports_that_contradict_on_a_rigid_end(tmp_path):
    """The reference node is moved by 1 mm and the nodes of the body are held at 0, in one list or in a later step: the later one won without a word."""
    end = "*NODE\n9001, 110, 6, 4\n9002, 110, 6, 4\n*RIGID BODY, NSET=XMAX, REF NODE=9001, ROT NODE=9002\n"
    for first, then in (("XMAX, 1, 1\n", "9001, 1, 1, 1\n"), ("9001, 1, 1, 1\n", "XMAX, 1, 1\n"), ("XMAX, 1, 1\n9001, 1, 1, 1\n", "")):
        text = deck(STEEL, "*STEP\n*STATIC\n" + "*BOUNDARY\n" * bool(then) + then + "*CLOAD\n9001, 2, 300\n*NODE FILE\nU\n*END STEP\n", BEAM, HELD, end); at = text.index("*STEP")
        (tmp_path / "job.inp").write_text(text[:at] + "*BOUNDARY\n" + first + text[at:]); code, why = decks.solve_fast(tmp_path, [])
        print(code, why); assert code == 3 and "cannot follow" in str(why), (first, then)


def test_equation_in_the_axes_of_a_rigid_end(tmp_path):
    """A node of a rigid body has axes of its own (*TRANSFORM) and an *EQUATION: the axes were left out without a word."""
    end = "*NODE\n9001, 110, 6, 4\n9002, 110, 6, 4\n*RIGID BODY, NSET=XMAX, REF NODE=9001, ROT NODE=9002\n*TRANSFORM, NSET=XMAX\n0, 1, 0, -1, 0, 0\n"
    a, b = BEAM["nset_face"]("xmax")[0], BEAM["nset_face"]("zmin")[len(BEAM["nset_face"]("zmin")) // 2]
    (tmp_path / "job.inp").write_text(deck(STEEL, "*STEP\n*STATIC\n*CLOAD\n9001, 2, 300\n*NODE FILE\nU\n*END STEP\n", BEAM, HELD, end + f"*EQUATION\n2\n{a}, 1, 1, {b}, 2, -1\n"))
    code, why = decks.solve_fast(tmp_path, []); print(code, why); assert code == 3 and "*TRANSFORM" in str(why)


# --- fibre plates against plate theory ------------------------------------------------------------------------------------------
PLY = (135000, 10000, 10000, 0.3, 0.3, 0.45, 5000, 5000, 3500)
PLATE = (200.0, 150.0, 4.0)
MESH = make_c3d10_block(32, 24, 3, *PLATE)


LAYER = {e: int(3 * np.mean([MESH["coords"][n][2] for n in c]) / PLATE[2]) for e, *c in (map(int, l.split(",")) for l in MESH["elems_str"].splitlines())}


PLIES = 0, 90, 0  # degrees between the fibres of each ply and x


def plate(steps):  # a simply supported plate of three plies, each with its fibres at an angle to x
    m, (a, b, t) = MESH, PLATE; ids = lambda f: fmt_ids(m["nset_face"](f)); edge = sorted({n for f in ("xmin", "xmax", "ymin", "ymax") for n in m["nset_face"](f)}); text = ""
    for k, q in enumerate(np.radians(PLIES)):
        text += (f"*ELSET, ELSET=PLY{k}\n{fmt_ids([e for e, l in LAYER.items() if l == k])}*ORIENTATION, NAME=OR{k}, SYSTEM=RECTANGULAR\n{np.cos(q):.12g}, {np.sin(q):.12g}, 0, {-np.sin(q):.12g}, {np.cos(q):.12g}, 0\n"
                 f"*SOLID SECTION, ELSET=PLY{k}, MATERIAL=PLY, ORIENTATION=OR{k}\n")
    at = lambda p: min(m["coords"], key=lambda n: math.dist(m["coords"][n], p))
    return (f"*NODE\n{m['nodes_str']}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}*NSET, NSET=EDGE\n{fmt_ids(edge)}*NSET, NSET=XMIN\n{ids('xmin')}*NSET, NSET=XMAX\n{ids('xmax')}"
            f"*MATERIAL, NAME=PLY\n*ELASTIC, TYPE=ENGINEERING CONSTANTS\n{', '.join(map(str, PLY[:8]))}\n{PLY[8]}\n*DENSITY\n1.6e-9\n{text}"
            f"*BOUNDARY\nEDGE, 3, 3\n{at((0, b / 2, t / 2))}, 1, 2\n{at((a, b / 2, t / 2))}, 2, 2\n{steps}")


def laminate():
    """The stiffness per area of a simply supported cross-ply plate against the wave w = sin(m pi x / a) sin(n pi y / b), with the shear of the plate (factor 5/6):
    J. N. Reddy, Mechanics of Laminated Composite Plates and Shells, 2nd ed., section 6.5. Also the ply stiffnesses Q11 Q12 Q22 Q66 and the plies' heights."""
    E1, E2, n12, (G12, G13, G23) = PLY[0], PLY[1], PLY[3], PLY[6:]; q = 1 - n12 ** 2 * E2 / E1; Q = np.array([(E1 / q, n12 * E2 / q, E2 / q, G12) if p == 0 else (E2 / q, n12 * E2 / q, E1 / q, G12) for p in PLIES])
    (a, b, t), z = PLATE, np.linspace(-PLATE[2] / 2, PLATE[2] / 2, len(PLIES) + 1); D11, D12, D22, D66 = ((z[1:] ** 3 - z[:-1] ** 3) / 3) @ Q; Ax, Ay = (5 / 6 * t * np.mean([(G13, G23)[::1 if p == 0 else -1][i] for p in PLIES]) for i in (0, 1))
    def S(m, n):
        x, y = m * math.pi / a, n * math.pi / b; K = np.array([[Ax * x * x + Ay * y * y, Ax * x, Ay * y], [Ax * x, D11 * x * x + D66 * y * y + Ax, (D12 + D66) * x * y], [Ay * y, (D12 + D66) * x * y, D66 * x * x + D22 * y * y + Ay]])
        return K[0, 0] - K[0, 1:] @ np.linalg.solve(K[1:, 1:], K[1:, 0])
    return S, Q


WAVES = [(m, n) for m in range(1, 5) for n in range(1, 5)]


def test_cross_ply_plate_frequencies():
    S, _ = laminate(); want = sorted(math.sqrt(S(m, n) / (1.6e-9 * PLATE[2])) / (2 * math.pi) for m, n in WAVES)
    near(solve(plate(modes()))["freq_hz"][:2], want[:2], 0.01)


def test_cross_ply_plate_buckling():
    """Pressed along x with the share of each ply in an even strain."""
    (a, b, t), (S, Q) = PLATE, laminate(); N = min(S(m, n) / (m * math.pi / a) ** 2 for m, n in WAVES); A11, A12, A22, _ = t * Q.mean(0); ex = N / (A11 - A12 ** 2 / A22); p = Q[:, 0] * ex - Q[:, 1] * ex * A12 / A22
    push = "".join(f"{e}, P{f}, {p[LAYER[e]]:.9g}\n" for side in ("xmin", "xmax") for e, f in MESH["faces"][side])
    f = solve(plate(f"*STEP\n*BUCKLE\n2\n*DLOAD\n{push}*NODE FILE\nU\n*END STEP\n"))["buckling_factors"][0]; print(f, N); assert f == pytest.approx(1, abs=0.015)


@pytest.mark.parametrize("what", ["modes", "buckle", "large"])
def test_a_ply_written_in_two_ways(what):
    """The 21 constants of a ply turned by hand give what its 9 constants with *ORIENTATION give."""
    R = decks.axes([1, 0.6, 0.2], np.array([-0.3, 1, 0.4])); full = decks.aniso(decks.turned(decks.numbers(decks.ENG), R))
    step, key = {"modes": (modes(), "freq_hz"), "buckle": (buckle(push(-1000)), "buckling_factors"), "large": (static(push(30000) + "*CLOAD\nXMAX, 3, 5\n", "*STEP, NLGEOM") + modes(PER), "freq_hz")}[what]
    near(solve(deck(full, step, BEAM, HELD))[key], solve(deck(decks.ENG, step, BEAM, HELD, axes=decks.SKEW))[key], 1e-6)


def test_heat_buckles_a_held_beam():
    """CalculiX takes no temperatures in *BUCKLE. A beam between two walls buckles when its heat strain is 4 pi^2 I / (A L^2)."""
    m = make_c3d10_block(20, 1, 1, 400.0, 12.0, 8.0)
    f = solve(deck(HEAT, buckle("*TEMPERATURE\nNALL, 120\n"), m, ENDS, START % 20))["buckling_factors"][0]
    assert f * 1.2e-5 * 100 == pytest.approx(4 * math.pi ** 2 * 8 ** 2 / 12 / 400 ** 2, rel=0.01)


# --- the stress and the plastic strain that the app shows and judges ----------------------------------------------------------
@pytest.mark.skipif(not os.path.exists(decks.ccx_exe()[0]), reason="ccx not found")
@pytest.mark.parametrize("hardening", ["ISOTROPIC", "KINEMATIC"])
def test_a_yielded_part_shows_what_its_gauss_points_hold(tmp_path, hardening):
    """A bent bar, yielding at its root, its outer half elastic. The stress at the nodes, taken from the Gauss points outwards, passes the yield
    curve; the judged fields do not, have the peak strain of the Gauss points, and leave the elastic half as it was. The peaks are CalculiX's."""
    m = BEAM; el = [l.split(",") for l in m["elems_str"].strip().splitlines()]; xyz = {int(l.split(",")[0]): float(l.split(",")[1]) for l in m["nodes_str"].strip().splitlines()}
    half = lambda e: sum(xyz[int(n)] for n in e[1:5]) / 4 > 50; ids = lambda k: fmt_ids([int(e[0]) for e in el if half(e) == k]); tip = m["nset_face"]("xmax")
    card = "*ELASTIC\n210000, 0.3\n" if hardening == "ISOTROPIC" else "*ELASTIC, TYPE=ENGINEERING CONSTANTS\n210000, 210000, 210000, 0.3, 0.3, 0.3, 80769.230769, 80769.230769\n80769.230769\n"  # CalculiX is wrong for kinematic hardening on the first card
    text = (f"*NODE\n{m['nodes_str']}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}*ELSET, ELSET=ROOT\n{ids(False)}*ELSET, ELSET=ARM\n{ids(True)}*NSET, NSET=XMIN\n{fmt_ids(m['nset_face']('xmin'))}"
            f"*MATERIAL, NAME=SOFT\n{card}*PLASTIC, HARDENING={hardening}\n200., 0.\n300., 0.05\n*MATERIAL, NAME=STIFF\n*ELASTIC\n210000, 0.3\n*SOLID SECTION, ELSET=ROOT, MATERIAL=SOFT\n*SOLID SECTION, ELSET=ARM, MATERIAL=STIFF\n"
            "*BOUNDARY\nXMIN, 1, 3\n*STEP, INC=200\n*STATIC\n0.05, 1., 1e-6, 0.05\n*CLOAD\n" + "".join(f"{n}, 3, {480 / len(tip)}\n" for n in tip) + "*NODE FILE\nU\n*EL FILE\nS, PEEQ\n*EL PRINT, ELSET=EALL, FREQUENCY=1000\nS, PEEQ\n*END STEP\n")
    (tmp_path / "job.inp").write_text(text)
    assert decks.solve_fast(tmp_path, ["plastic_strain", "judged_stress", "judged_plastic_strain"]) == (0, None)
    R = decks.read_res(tmp_path / "job.res"); peaks = json.loads((tmp_path / "fs.json").read_text())["gauss_points_per_step"][0]
    vm = lambda f, on: max(von_mises(s) for n, s in R[f, 1, 0].items() if on(xyz[n]))
    root, arm, strain = lambda x: x < 45, lambda x: x > 55, max(v[0] for v in R["judged_plastic_strain", 1, 0].values())
    print(vm("stress", root), vm("judged_stress", root), peaks)
    assert strain == pytest.approx(peaks["ROOT"]["plastic_strain"], rel=1e-6) and peaks["ARM"]["plastic_strain"] == 0 and strain > 1e-3
    curve = 200 + 2000 * strain; assert peaks["ROOT"]["mises"] <= curve * (1 + 1e-5) < vm("stress", root) / 1.5
    assert vm("judged_stress", root) < 1.05 * curve  # an element whose points are all just under the curve still extrapolates: 3 % here
    assert vm("judged_stress", arm) == pytest.approx(vm("stress", arm), rel=1e-6)

    p, env = decks.ccx_exe(); subprocess.run([p, "job"], cwd=tmp_path, env=env, check=True, capture_output=True)
    rows = {"stresses": {}, "equivalent": {}}; now = None
    for l in (tmp_path / "job.dat").read_text().splitlines():
        w = l.split()
        if w and w[0] in rows: now = rows[w[0]]
        elif w and w[0].isdigit(): now[int(w[0]), int(w[1])] = [float(x) for x in w[2:]]
    soft = {int(e[0]) for e in el if not half(e)}
    ref = max(von_mises(s) for (e, _), s in rows["stresses"].items() if e in soft)
    assert peaks["ROOT"]["mises"] == pytest.approx(ref, rel=1e-3)
    assert strain == pytest.approx(max(v[0] for v in rows["equivalent"].values()), rel=5e-3)
