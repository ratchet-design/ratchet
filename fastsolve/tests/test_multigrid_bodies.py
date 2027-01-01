"""The groups of the multigrid's coarse level (amg.cpp) stay within one solid body.

Run:
    python -m pytest -q fastsolve/tests/test_multigrid_bodies.py
"""
import json
import os

import numpy as np

from test_nonlinear import fmt_ids, make_c3d10_block, run_fastsolve


def _block(div, size, origin, base):
    """Nodes, elements and the bottom and top faces of a C3D10 block whose ids start after `base`."""
    nodes, elems, _, _ = make_c3d10_block(*div, *size)
    N = {int(l.split(",")[0]) + base: np.array([float(v) for v in l.split(",")[1:4]]) + origin for l in nodes.splitlines()}
    E = [[int(v) + base for v in l.split(",")] for l in elems.splitlines()]
    corners = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))
    low, up = ([(e[0], f + 1) for e in E for f, c in enumerate(corners) if all(abs(N[e[1 + i]][2] - z) < 1e-9 for i in c)] for z in (origin[2], origin[2] + size[2]))
    return N, E, low, up


def _dragged_beam(k):
    """A beam clamped at one end, 0.05 mm above a pad under its other half: pressed down and pulled along its axis."""
    A = _block((10 * k, 2 * k, k), (100.0, 20.0, 8.0), np.zeros(3), 0)
    B = _block((6 * k, 3 * k, k), (55.0, 24.0, 12.0), np.array([50.0, -2.0, -12.05]), 1000000)
    ids = lambda b, inside: [n for n, c in b[0].items() if inside(c)]
    first = {e[0]: e[1] for e in A[1]}
    tip, over = ids(A, lambda c: c[0] > 99.999), ids(A, lambda c: c[2] > 7.999 and c[0] > 50.0)
    t = "*NODE\n" + "".join(f"{n}, {x:.12g}, {y:.12g}, {z:.12g}\n" for b in (A, B) for n, (x, y, z) in b[0].items())
    t += "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + "".join(", ".join(map(str, e)) + "\n" for b in (A, B) for e in b[1])
    for name, n in (("FIX", ids(A, lambda c: c[0] < 1e-9)), ("BASE", ids(B, lambda c: c[2] < -12.049)), ("TIP", tip), ("OVER", over)):
        t += f"*NSET, NSET={name}\n" + fmt_ids(n)
    t += "*SURFACE, NAME=LOW, TYPE=ELEMENT\n" + "".join(f"{e}, S{f}\n" for e, f in A[2] if A[0][first[e]][0] >= 50.0)
    t += "*SURFACE, NAME=UP, TYPE=ELEMENT\n" + "".join(f"{e}, S{f}\n" for e, f in B[3])
    t += "*MATERIAL, NAME=M\n*ELASTIC\n210000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=M\n"
    t += "*SURFACE INTERACTION, NAME=I\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n5e4\n*FRICTION\n0.25, 1e4\n"
    t += "*CONTACT PAIR, INTERACTION=I, TYPE=SURFACE TO SURFACE\nLOW, UP\n"
    t += "*BOUNDARY\nFIX, 1, 3\nBASE, 1, 3\n*STEP, NLGEOM\n*STATIC\n0.1, 1., 1e-5, 0.5\n*CLOAD\n"
    return t + f"OVER, 3, {-8000.0 / len(over):.12g}\nTIP, 1, {12000.0 / len(tip):.12g}\n*NODE FILE\nU\n*END STEP\n"


def test_coarse_groups_stay_within_one_body(monkeypatch):
    """Groups across the gap tied the beam to the pad on the coarse level: 28 linear rounds per Newton round here, now 10."""
    monkeypatch.setenv("FS_NL_DIRECT", "0")
    r, d = run_fastsolve(_dragged_beam(3), "--json", "@/out.json")
    assert r.returncode == 0, r.stderr
    with open(os.path.join(d, "out.json")) as f:
        j = json.load(f)
    assert j["iters"] <= 15 * j["newton_iters"], (j["iters"], j["newton_iters"])
