"""One-solve AM build (--am-onesolve, src/am_onesolve.hpp) against the exact step-by-step solve.

The decks: a block on a 2-layer baseplate (bottom clamped), n build layers with an inline *INHERENT STRAIN, added
strain-free one layer at a time (two steps a layer, or one step a layer with a ramped strain and a breakpoint at 1e-7
as am/deck_gen writes), and a last step that cuts the baseplate off and holds the part 3-2-1.
"""
import os
import struct

import pytest

from test_nonlinear import _make_two_contact_blocks, make_c3d10_block, run_fastsolve

NX, NY, NB, LX, LY, H = 4, 3, 2, 8.0, 6.0, 0.5


def _ids(ids, per=8):
    ids = list(ids)
    return "".join(", ".join(str(v) for v in ids[i:i + per]) + "\n" for i in range(0, len(ids), per))


def _eig(k):
    return f"-3e-3, -2.5e-3, -2e-3, {3e-4 * (1 + k % 3):.6g}, -2e-4, 1e-4"


def am_deck(n_layers, nlgeom=True, one_step=False, cutoff=True, plastic=False, mid_remove=False):
    nz = NB + n_layers
    nodes, elems, nid, meta = make_c3d10_block(NX, NY, nz, LX, LY, H * nz)
    gx, gy = 2 * NX + 1, 2 * NY + 1
    sets = {k: [] for k in range(n_layers + 1)}
    for m in meta:
        sets[0 if m["iz"] < NB else m["iz"] - NB + 1].append(m["eid"])
    kz = 2 * NB
    out = ["*NODE\n", nodes, "*ELEMENT, TYPE=C3D10, ELSET=EALL\n", elems]
    out.append("*NSET, NSET=NBOT\n" + _ids(nid(i, j, 0) for i in range(gx) for j in range(gy)))
    out.append(f"*NSET, NSET=NA\n{nid(0, 0, kz)}\n*NSET, NSET=NB\n{nid(gx - 1, 0, kz)}\n*NSET, NSET=NC\n{nid(0, gy - 1, kz)}\n")
    out.append("*ELSET, ELSET=BASE\n" + _ids(sets[0]))
    for k in range(1, n_layers + 1):
        out.append(f"*ELSET, ELSET=L{k}\n" + _ids(sets[k]))
    out.append("*MATERIAL, NAME=M1\n*ELASTIC\n110000.0, 0.3\n" + ("*PLASTIC\n200., 0.\n400., 0.1\n" if plastic else ""))
    out.append("*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n*BOUNDARY\nNBOT, 1, 3, 0.0\n")
    if one_step:
        out.append("*AMPLITUDE, NAME=BIRTH_BP\n0.0, 0.0, 1e-7, 0.0, 1.0, 1.0\n")
    head = "*STEP" + (", NLGEOM" if nlgeom else "") + ", INC=100\n*STATIC\n1.0, 1.0, 1e-9, 1.0\n"
    req = "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    add = "*MODEL CHANGE, TYPE=ELEMENT, ADD=" + ("STRAIN FREE" if nlgeom else "WITH STRAIN") + "\n"
    rest = [f"L{k}" for k in range(2, n_layers + 1)]
    out.append(head + ("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n" + _ids(rest) if rest else "")
               + f"*INHERENT STRAIN\nL1, {_eig(1)}\n" + req)
    for k in range(2, n_layers + 1):
        if one_step:
            out.append(head + add + f"L{k}\n*CLOAD, AMPLITUDE=BIRTH_BP\n{nid(0, 0, 0)}, 1, 0.0\n"
                       + f"*INHERENT STRAIN, RAMP=YES\nL{k}, {_eig(k)}\n" + req)
        else:
            out.append(head + add + f"L{k}\n" + req)
            out.append(head + f"*INHERENT STRAIN\nL{k}, {_eig(k)}\n" + req)
        if mid_remove and k == 3:
            out.append(head + "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nL3\n" + req)
    if cutoff:
        out.append(head + "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nBASE\n*BOUNDARY, OP=NEW\nNA, 1, 3, 0.0\nNB, 2, 3, 0.0\nNC, 3, 3, 0.0\n" + req)
    return "".join(out)


def _f64(path):
    with open(path, "rb") as f:
        b = f.read()
    return struct.unpack(f"<{len(b) // 8}d", b)


def solve(deck, *flags):
    r, d = run_fastsolve(deck, "--tol", "1e-8", "--threads", "4", "--write-u", "@/u.bin", "--write-vm", "@/vm.bin", "--verbose", *flags)
    assert r.returncode == 0, f"fastsolve failed (rc={r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    U, VM = _f64(os.path.join(d, "u.bin")), _f64(os.path.join(d, "vm.bin"))
    return U, VM, r.stderr


def errors(deck, steps_from_end, *flags):
    """Per compared step (the last `steps_from_end`): peak vm, worst point vm and displacement errors, relative."""
    Ua, Va, _ = solve(deck)
    Ub, Vb, log = solve(deck, "--am-onesolve", *flags)
    n = len(Va) // deck.count("*END STEP")
    ns = len(Va) // n
    assert len(Vb) == len(Va) and len(Ub) == len(Ua) == 3 * n * ns
    out = []
    for s in range(ns - steps_from_end, ns):
        va, vb = Va[n * s:n * (s + 1)], Vb[n * s:n * (s + 1)]
        ua, ub = Ua[3 * n * s:3 * n * (s + 1)], Ub[3 * n * s:3 * n * (s + 1)]
        pa = max(va)
        umax = max(sum(ua[3 * i + c] ** 2 for c in range(3)) ** 0.5 for i in range(n))
        du = max(sum((ub[3 * i + c] - ua[3 * i + c]) ** 2 for c in range(3)) ** 0.5 for i in range(n))
        out.append((abs(max(vb) - pa) / pa, max(abs(x - y) for x, y in zip(va, vb)) / pa, du / umax))
    return out, log


def test_small_strain_exact():
    errs, log = errors(am_deck(8, nlgeom=False), 15)
    assert "am-onesolve:" in log and "step by step" not in log, log[-2000:]
    worst = max(max(e) for e in errs)
    assert worst < 1e-6, errs


# With 24 layers the default band of 8 layers leaves 1.1 % of the peak stress and 1.9 % of the displacement (measured 2026-12-29)
TOO_COARSE = pytest.mark.xfail(strict=True, reason="the error of the default 8-layer band grows with the number of layers")


@pytest.mark.parametrize("n_layers,one_step", [(12, False), (12, True), pytest.param(24, False, marks=TOO_COARSE)])
def test_nlgeom_build_and_cutoff(n_layers, one_step):
    errs, log = errors(am_deck(n_layers, one_step=one_step), 2)
    assert "am-onesolve:" in log and "step by step" not in log, log[-2000:]
    for peak, point, disp in errs:
        assert peak <= 5e-3 and point <= 5e-3 and disp <= 6e-3, errs


def test_nlgeom_with_a_full_band():
    """With every layer in the band nothing is left out: the steps' answer, up to the Newton passes."""
    errs, log = errors(am_deck(24), 2, "--am-fine-layers", "24")
    assert "step by step" not in log, log[-2000:]
    assert max(max(e) for e in errs) < 2e-5, errs


@pytest.mark.parametrize("kind", ["plastic", "mid_remove", "contact"])
def test_fallback_is_the_step_by_step_solve(kind):
    if kind == "contact":
        deck = _make_two_contact_blocks()
    else:
        deck = am_deck(4, plastic=kind == "plastic", mid_remove=kind == "mid_remove")
    Ua, Va, _ = solve(deck)
    Ub, Vb, log = solve(deck, "--am-onesolve")
    assert "am-onesolve: step by step" in log, log[-2000:]
    assert Ua == Ub and Va == Vb
