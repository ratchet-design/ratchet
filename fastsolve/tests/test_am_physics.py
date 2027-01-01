"""Metal-AM solver physics against CalculiX 2.24 (ccx is the reference only, never the solver):

* J2 *PLASTIC with thermal / inherent eigenstrain, small strain and NLGEOM (load, unload, residual plastic strain)
* multi-layer plastic AM builds with strain-free element birth and a baseplate cut-off
* *CLOAD / *DLOAD carry-over between steps (OP=MOD / OP=NEW, STEP TIME vs TOTAL TIME amplitudes, perturbation)
* 6-component anisotropic inherent strain (*INHERENT STRAIN inline and FSEIG001 files, *EXPANSION, TYPE=ANISO)

ccx 2.24 note for the anisotropic cases: under NLGEOM, modifystressstiff.f maps the stress of an isotropic elastic
material back with the isotropic factor 1 + eth(1) (the first thermal strain component only) for every expansion
type. That is the multiplicative thermal split for an isotropic expansion, but not for *EXPANSION, TYPE=ANISO, so ccx
has no exact NLGEOM reference for an anisotropic eigenstrain. The anisotropic cases therefore compare small strain
with ccx, NLGEOM at tiny strain (where the quirk is of the order of the strain itself) with ccx, and check
NLGEOM at full strain by objectivity (a rotated model gives the rotated answer) and a stress-free free expansion.

ccx's default static convergence (*CONTROLS, FIELD) is loose for plasticity, so the plastic ccx references run
with tight field tolerances; fastsolve gets the deck without that card.
"""

import math
import os
import re

import pytest

from test_am_build import compare_with_ccx, make_am_deck, run_ccx_ref, _check
from test_eigenstrain import Block, nset, read_bin, run_ccx, run_fs, solve_and_compare
from test_inherent_strain import row, tmp_path_of, write_fseig
from test_nonlinear import run_fastsolve

PLASTIC = "*PLASTIC\n150., 0.\n450., 0.02\n"
TIGHT = "*CONTROLS, PARAMETERS=FIELD\n1e-9, 1e-9, 1e-9\n"
OUT = "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"


def _tight(deck):
    """ccx-only copy of a deck with tight Newton field tolerances after every *STATIC card (and its data line)."""
    lines, out = deck.split("\n"), []
    for i, ln in enumerate(lines):
        out.append(ln)
        nxt = lines[i + 1] if i + 1 < len(lines) else "*"
        if (ln.upper().startswith("*STATIC") and nxt.startswith("*")) or \
                (i > 0 and lines[i - 1].upper().startswith("*STATIC") and not ln.startswith("*")):
            out.append(TIGHT.rstrip("\n"))
    assert len(out) > len(lines)
    return "\n".join(out)


def _plastic(deck):
    """Add a linear-hardening J2 *PLASTIC card to every layer material of a make_am_deck deck (the base stays elastic)."""
    out = re.sub(r"(\*EXPANSION\n[^\n]+\n)", lambda m: m.group(1) + PLASTIC, deck)
    assert out != deck
    return out


def _small(deck):
    return deck.replace("*STEP, NLGEOM", "*STEP")


# --------------------------------------------------------------------------------------------------------------
# 1. Constrained bar yielding under a thermal or inherent eigenstrain: load, elastic unload, residual plastic strain
# --------------------------------------------------------------------------------------------------------------
E_BAR, ETH = 200000.0, -1.5e-3


def _bar_deck(nlgeom, inherent):
    """Bar held axially at both ends (x), shrink eps* = ETH (step 1), then eps* back to 0 (step 2).
    The thermal form (*EXPANSION + *TEMPERATURE) is the ccx reference; the inherent form gives the same eigenstrain
    through the native *INHERENT STRAIN card."""
    b = Block(4, 1, 1, 4.0, 1.0, 1.0)
    st = "*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0\n" if nlgeom else "*STEP, INC=100\n*STATIC\n0.25, 1.0\n"
    head = (b.mesh() + b.plane("X0", 0, 0) + b.plane("X1", 0, -1) + b.plane("Y0", 1, 0) + b.plane("Z0", 2, 0)
            + f"*MATERIAL, NAME=M\n*ELASTIC\n{E_BAR:g}, 0.3\n" + ("" if inherent else f"*EXPANSION, ZERO=0.0\n{ETH:g}\n")
            + PLASTIC + "*SOLID SECTION, ELSET=EALL, MATERIAL=M\n"
            + ("" if inherent else "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n")
            + "*BOUNDARY\nX0, 1, 1\nX1, 1, 1\nY0, 2, 2\nZ0, 3, 3\n")
    if inherent:
        s1 = "*INHERENT STRAIN\n" + row("EALL", (ETH,))
        s2 = "*INHERENT STRAIN, OP=NEW\n"
    else:
        s1, s2 = "*TEMPERATURE\nNALL, 1.0\n", "*TEMPERATURE\nNALL, 0.0\n"
    return b, head + st + s1 + OUT + st + s2 + OUT


@pytest.mark.parametrize("nlgeom", [False, True], ids=["small", "nlgeom"])
def test_ccx_constrained_bar_plastic_eigenstrain(nlgeom):
    b, ref = _bar_deck(nlgeom, inherent=False)
    frd = run_ccx(_tight(ref))
    for inherent in (False, True):
        deck = _bar_deck(nlgeom, inherent)[1]
        j, u, vm, _ = solve_and_compare(b, deck, frd)
        print(f"bar nlgeom={nlgeom} inherent={inherent}: u_err/step={j['u_err_rel_per_step']} "
              f"vm_err/step={j['vm_peak_err_rel_per_step']}")
        assert len(u) == 2
        assert max(j["u_err_rel_per_step"]) < 2e-5, j
        assert max(j["vm_peak_err_rel_per_step"]) < 2e-5, j
    if not nlgeom:
        # 1D closed form (sigma_y = 150 + H ep, H = 15000): 0 = sigma/E + ep + eth
        H = 300.0 / 0.02
        s1 = (150.0 + H * (-ETH)) / (1.0 + H / E_BAR)
        ep = -ETH - s1 / E_BAR
        s2 = -E_BAR * ep  # elastic unload: |s2| < s1 keeps the residual plastic strain
        assert abs(s2) < s1
        for k, s in ((0, s1), (1, abs(s2))):
            err = max(abs(vm[k][n - 1] - s) for n in b.used) / s
            assert err < 1e-7, (k, err)


# --------------------------------------------------------------------------------------------------------------
# 2. Plastic AM builds: strain-free birth (ADD) on the deformed lower layers, then the baseplate cut-off.
# ccx accepts *MODEL CHANGE, ADD in a small-strain step only because *PLASTIC makes the model nonlinear. A strain-free
# born point starts from ccx's additive Green-strain subtraction (E - E_birth), with its plastic state at zero.
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("nlgeom", [True, False], ids=["nlgeom", "small"])
def test_ccx_am_plastic_build_cutoff(nlgeom):
    deck, info = make_am_deck(3, cutoff=True)
    deck = _plastic(deck)
    if not nlgeom:
        deck = _small(deck)
    capped = lambda n: re.sub(r"(\*STATIC\n)[^\n]*", rf"\g<1>{1 / n}, 1.0, 1e-5, {1 / n}", deck)
    halves, short = run_ccx_ref(_tight(capped(2))), run_ccx_ref(_tight(capped(20)))
    _check(compare_with_ccx(capped(2), info, halves), "plastic AM build + cut-off")
    # Left to choose, fastsolve shortens increments whose plastic strain is too coarse (FS_PLASTIC_REJECT), ccx does not:
    # it has to come closer to the answer of short increments than the two halves do
    worst = lambda errs, k: max(e[k] for e in errs)
    own, coarse = compare_with_ccx(deck, info, short), compare_with_ccx(capped(2), info, short)
    assert worst(own, 0) < 0.4 * worst(coarse, 0) and worst(own, 1) < 0.4 * worst(coarse, 1), (own, coarse)


def test_small_strain_elastic_strain_free_add_rejected():
    """Without *PLASTIC and without NLGEOM the model is linear: ccx and fastsolve refuse ADD=STRAIN FREE."""
    deck, _ = make_am_deck(2)
    r, _ = run_fastsolve(_small(deck))
    assert r.returncode == 1 and "no meaning in a purely linear step" in r.stderr, r.stderr


# --------------------------------------------------------------------------------------------------------------
# 3. *CLOAD / *DLOAD carry-over. ccx rules (probed on ccx 2.24): a load holds into later steps until OP=NEW; the
# first row of a step on a key replaces the carried value, more rows on it in the same step add; GRAV is keyed by
# (set, direction), so a new direction adds a second gravity load. A STEP TIME amplitude holds its end value in
# later steps, a TOTAL TIME one stays live. A load switched from constant to an amplitude follows amp(t) * value.
# --------------------------------------------------------------------------------------------------------------
def _carry_deck(nlgeom):
    b = Block(4, 1, 1, 6.0, 1.0, 1.0)
    gx, gy, gz = b.g
    tip, tipc = b.nid(gx - 1, gy - 1, gz - 1), b.nid(gx - 1, 0, gz - 1)
    top = [(m["eid"], fi) for m in b.meta for fi in m["z_top_faces"]]
    half = top[len(top) // 2:]
    nl = "NLGEOM, " if nlgeom else ""
    gen = lambda dt, t: f"*STEP, {nl}INC=100\n*STATIC\n{dt}, {t}\n"
    p = lambda faces, v: "".join(f"{e}, P{f}, {v}\n" for e, f in faces)
    deck = (
        b.mesh() + b.plane("X0", 0, 0)
        + "*MATERIAL, NAME=M\n*ELASTIC\n5000.0, 0.3\n*DENSITY\n0.2\n*SOLID SECTION, ELSET=EALL, MATERIAL=M\n"
        + "*AMPLITUDE, NAME=AS\n0., 0., 1., 0.5, 2., 1.5\n"
        + "*AMPLITUDE, NAME=AT, TIME=TOTAL TIME\n0., 0., 1., 1., 3., 2., 10., 2.\n"
        + "*BOUNDARY\nX0, 1, 3\n"
        # 1: constant CLOAD + pressure, TOTAL TIME CLOAD, STEP TIME gravity
        + gen(0.25, 1.0) + f"*CLOAD\n{tip}, 3, 0.4\n*CLOAD, AMPLITUDE=AT\n{tipc}, 2, 0.15\n"
        + "*DLOAD\n" + p(top, 0.2) + "*DLOAD, AMPLITUDE=AS\nEALL, GRAV, 9.81, 0., 0., -1.\n" + OUT
        # 2 (2 s long): nothing new: constants hold, AS freezes at AS(1) = 0.5, AT stays live (AT(3) = 2)
        + gen(0.5, 2.0) + OUT
        # 3: OP=MOD replace + add on one key, half the pressure switches to an amplitude, gravity in a new direction
        + gen(0.25, 1.0) + f"*CLOAD\n{tip}, 3, 0.8\n{tip}, 3, 0.2\n"
        + "*DLOAD, AMPLITUDE=AS\n" + p(half, 0.4) + "*DLOAD\nEALL, GRAV, 9.81, 0., -1., 0.\n" + OUT
        # 4: *CLOAD, OP=NEW drops every nodal load (ramped out) and adds a new one; the pressures and gravity hold
        + gen(0.25, 1.0) + f"*CLOAD, OP=NEW\n{tip}, 1, 0.3\n" + OUT
        # 5: perturbation: applies carried DLOADs with its own *CLOAD, OP=NEW (which persists into step 6, as in ccx)
        + f"*STEP, PERTURBATION\n*STATIC\n*CLOAD, OP=NEW\n{tip}, 2, 0.05\n" + OUT
        # 6: *DLOAD, OP=NEW ramps the pressures and gravity out; the step-5 CLOAD holds
        + gen(0.25, 1.0) + "*DLOAD, OP=NEW\n" + OUT
    )
    return b, deck


@pytest.mark.parametrize("nlgeom", [True, False], ids=["nlgeom", "small"])
def test_ccx_cload_dload_carryover(nlgeom):
    """Steps 1-4 and 6 vs ccx. The perturbation step (5) applies the carried pressures and gravity with its own
    *CLOAD, OP=NEW, and that OP=NEW holds into step 6, as in ccx (one load state for all steps). Its own response is
    checked loosely under NLGEOM only, as in test_ccx_perturbation_three_step_and_nh_fd: about a small-strain base, ccx
    does not give the linear response (with the same loads its perturbation answer differs from the following linear
    step), so there it is not a reference."""
    b, deck = _carry_deck(nlgeom)
    frd = run_ccx(_tight(deck) if nlgeom else deck)
    j, u, _, _ = solve_and_compare(b, deck, frd)
    eu, ev = j["u_err_rel_per_step"], j["vm_peak_err_rel_per_step"]
    print(f"carry-over nlgeom={nlgeom}: u_err/step={eu} vm_err/step={ev}")
    assert j["n_steps"] == 6
    gen = [0, 1, 2, 3, 5]
    assert max(eu[s] for s in gen) < 2e-5, eu
    assert max(ev[s] for s in gen) < 5e-5, ev
    if nlgeom:
        assert eu[4] < 5e-3 and ev[4] < 5e-2, (eu, ev)
    # step 2 differs from step 1 (AT is live)
    assert max(abs(x - y) for p, q in zip(u[0], u[1]) for x, y in zip(p, q)) > 1e-3


# --------------------------------------------------------------------------------------------------------------
# 4. 6-component anisotropic inherent strain
# --------------------------------------------------------------------------------------------------------------
A6 = (-3.0e-3, -2.0e-3, 1.0e-3, 5.0e-4, -4.0e-4, 3.0e-4)   # native order xx yy zz xy yz zx, tensor shear
E_AM = "*ELASTIC\n110000.0, 0.34\n"


def _t3(e):
    xx, yy, zz, xy, yz, zx = e
    return [[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]]


def _e6(t):
    return (t[0][0], t[1][1], t[2][2], t[0][1], t[1][2], t[2][0])


def _rot(axis, deg):
    a = [c / math.sqrt(sum(v * v for v in axis)) for c in axis]
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x, y, z = a
    return [[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]]


def _rotate_e6(e, R):
    t = _t3(e)
    return _e6([[sum(R[i][k] * t[k][l] * R[j][l] for k in range(3) for l in range(3)) for j in range(3)] for i in range(3)])


def _aniso(e, scale=1.0):
    """*EXPANSION, TYPE=ANISO (ccx order 11 22 33 12 13 23) for a unit temperature change; ccx reads at most 20 characters a field."""
    xx, yy, zz, xy, yz, zx = (scale * v for v in e)
    return "*EXPANSION, TYPE=ANISO, ZERO=0.0\n" + ", ".join(f"{v:.13e}" for v in (xx, yy, zz, xy, zx, yz)) + "\n"


def _rotate_mesh(b, R):
    out = []
    for ln in b.nodes.splitlines():
        if not ln.strip():
            continue
        w = ln.split(",")
        x = [float(v) for v in w[1:4]]
        y = [sum(R[i][k] * x[k] for k in range(3)) for i in range(3)]
        out.append(f"{w[0]}, {y[0]:.17g}, {y[1]:.17g}, {y[2]:.17g}\n")
    return "*NODE\n" + "".join(out) + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + b.elems + nset("NALL", range(1, b.n + 1))


def test_ccx_aniso_free_expansion():
    """Free body on a 3-2-1 support: the inherent strain gives zero stress, and sym(grad u) = eps* (small strain).
    Inline rows, a FSEIG001 file and ccx *EXPANSION, TYPE=ANISO agree; NLGEOM stays stress-free at full strain."""
    b = Block(2, 2, 2, 1.0, 1.0, 1.0)
    o, xa, ya = b.nid(0, 0, 0), b.nid(4, 0, 0), b.nid(0, 4, 0)
    sup = "*BOUNDARY\n%d, 1, 3\n%d, 2, 3\n%d, 3, 3\n" % (o, xa, ya)
    head = b.mesh() + "*MATERIAL, NAME=M\n" + E_AM
    sec = "*SOLID SECTION, ELSET=EALL, MATERIAL=M\n"
    ref = (head + _aniso(A6) + sec + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n" + sup
           + "*STEP\n*STATIC\n*TEMPERATURE\nNALL, 1.0\n" + OUT)
    frd = run_ccx(ref)
    fseig = write_fseig(tmp_path_of("e.fseig"), [[(m["eid"], A6) for m in b.meta]])
    for nlgeom in (False, True):
        st = "*STEP, NLGEOM\n*STATIC\n" if nlgeom else "*STEP\n*STATIC\n"
        for card, files in (("*INHERENT STRAIN\n" + row("EALL", A6), None),
                            ("*INHERENT STRAIN, FILE=e.fseig\n", {"e.fseig": fseig})):
            deck = head + sec + sup + st + card + OUT
            j, u, vm, _ = solve_and_compare(b, deck, frd, files=files)
            assert max(vm[0][n - 1] for n in b.used) < 1e-6 * 110000.0 * 3e-3, (nlgeom, card)
            if not nlgeom:
                assert j["u_err_rel"] < 2e-5, j
                # u = (eps* + W) X with a small rotation W: check the symmetric part of the displacement gradient
                g = [[(u[0][b.nid(*[4 if c == k else 0 for c in range(3)]) - 1][i]) for k in range(3)] for i in range(3)]
                e = _t3(A6)
                assert max(abs(0.5 * (g[i][k] + g[k][i]) - e[i][k]) for i in range(3) for k in range(3)) < 1e-10


def _layered(theta=67.0):
    """Two-layer cantilever clamped at x = 0, layer 1 with eps*, layer 2 with eps* rotated by theta about z (a scan
    rotation between layers)."""
    b = Block(6, 2, 2, 6.0, 2.0, 1.0)
    e_lay = {0: A6, 1: _rotate_e6(A6, _rot((0, 0, 1), theta))}
    lay = {m["eid"]: m["iz"] for m in b.meta}
    return b, e_lay, lay


def test_ccx_aniso_rotated_layers_small_and_tiny_nlgeom():
    """67 degree rotated layered inherent strain from a FSEIG001 file (and the same rows inline) vs ccx
    *EXPANSION, TYPE=ANISO per layer: small strain, and NLGEOM at 1e-3 of the strain, where the geometric effect and
    the ccx 1 + eth(1) quirk are both of the order of the strain. The tiny NLGEOM answer scaled back up must also
    match the small-strain one."""
    b, e_lay, lay = _layered()
    sets = "".join(nset(f"E{k}", [e for e, z in lay.items() if z == k], "ELSET") for k in (0, 1))
    fixed = b.mesh() + b.plane("X0", 0, 0) + sets
    nat_head = fixed + "*MATERIAL, NAME=M\n" + E_AM + "*SOLID SECTION, ELSET=EALL, MATERIAL=M\n*BOUNDARY\nX0, 1, 3\n"
    u_by = {}
    for scale, nlgeom in ((1.0, False), (1e-3, True)):
        st = "*STEP, NLGEOM\n*STATIC\n" if nlgeom else "*STEP\n*STATIC\n"
        ref = (fixed + "".join(f"*MATERIAL, NAME=M{k}\n" + E_AM + _aniso(e_lay[k], scale) for k in (0, 1))
               + "".join(f"*SOLID SECTION, ELSET=E{k}, MATERIAL=M{k}\n" for k in (0, 1))
               + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n*BOUNDARY\nX0, 1, 3\n"
               + st + "*TEMPERATURE\nNALL, 1.0\n" + OUT)
        frd = run_ccx(_tight(ref) if nlgeom else ref)
        recs = [(e, tuple(scale * v for v in e_lay[z])) for e, z in lay.items()]
        fseig = write_fseig(tmp_path_of("lay.fseig"), [recs])
        deck = nat_head + st + "*INHERENT STRAIN, FILE=lay.fseig\n" + OUT
        j, u, _, _ = solve_and_compare(b, deck, frd, files={"lay.fseig": fseig})
        print(f"rotated layers scale={scale:g} nlgeom={nlgeom}: u_err={j['u_err_rel']:.2e} vm_err={j['vm_peak_err_rel']:.2e}")
        assert j["u_err_rel"] < 2e-5 and j["vm_peak_err_rel"] < 5e-5, j
        u_by[nlgeom] = u[0]
        inline = nat_head + st + "*INHERENT STRAIN\n" + "".join(row(e, v) for e, v in recs) + OUT
        _, d = run_fs(inline, "--tol", "1e-10", "--write-u", "@/u.bin")
        u_in = read_bin(os.path.join(d, "u.bin"), 3, b.n)[0]
        peak = max(abs(y) for q in u[0] for y in q)
        assert max(abs(x - y) for p, q in zip(u_in, u[0]) for x, y in zip(p, q)) < 1e-9 * peak
    peak = max(abs(y) for q in u_by[False] for y in q)
    err = max(abs(x / 1e-3 - y) for p, q in zip(u_by[True], u_by[False]) for x, y in zip(p, q)) / peak
    print(f"rotated layers tiny NLGEOM (scaled) vs small: rel={err:.2e}")
    assert err < 5e-5, err


def test_aniso_nlgeom_objectivity():
    """NLGEOM at full strain: the whole model (mesh, clamp and the 67 degree layered inherent strain) rotated by R
    gives u_R(R X) = R u(X)."""
    b, e_lay, lay = _layered()
    R = _rot((1.0, 2.0, 3.0), 41.0)
    out = {}
    for name, Rm in (("ref", None), ("rot", R)):
        mesh = b.mesh() if Rm is None else _rotate_mesh(b, Rm)
        recs = [(e, e_lay[z] if Rm is None else _rotate_e6(e_lay[z], Rm)) for e, z in lay.items()]
        deck = (mesh + b.plane("X0", 0, 0) + "*MATERIAL, NAME=M\n" + E_AM
                + "*SOLID SECTION, ELSET=EALL, MATERIAL=M\n*BOUNDARY\nX0, 1, 3\n"
                + "*STEP, NLGEOM, INC=100\n*STATIC\n0.5, 1.0\n*INHERENT STRAIN\n" + "".join(row(e, s) for e, s in recs) + OUT)
        _, d = run_fs(deck, "--tol", "1e-12", "--write-u", "@/u.bin")
        out[name] = read_bin(os.path.join(d, "u.bin"), 3, b.n)[0]
    peak = max(abs(y) for q in out["ref"] for y in q)
    err = max(abs(out["rot"][n - 1][i] - sum(R[i][k] * out["ref"][n - 1][k] for k in range(3)))
              for n in b.used for i in range(3)) / peak
    print(f"objectivity: peak u {peak:.3e}, rel err {err:.2e}")
    assert peak > 1e-3 and err < 1e-8, err
