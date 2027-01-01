"""A load that is held changes nothing: finite sliding, surface to surface, with friction (NONLINEAR.md, "Friction from one increment to the next").

Run:
    python -m pytest -q fastsolve/tests/test_friction_hold.py

FASTSOLVE_EXE: the solver, instead of the one in build/.
"""
import json
import os
import subprocess
from itertools import permutations

import numpy as np
import pytest

EXE = os.environ.get("FASTSOLVE_EXE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "fastsolve.exe" if os.name == "nt" else "fastsolve")
EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
FACES = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]


class Box:
    """C3D10 box on a regular grid, six tetrahedra per cell; shape bends it."""

    def __init__(self, div, size, origin=(0.0, 0.0, 0.0), shape=None, node0=0, elem0=0):
        self.div, self.node0, self.elem0 = tuple(div), node0, elem0
        g = 2 * np.array(div) + 1
        self.g = g
        self.ijk = np.stack(np.meshgrid(*map(np.arange, g), indexing="ij"), -1).reshape(-1, 3)
        xyz = self.ijk / (g - 1.0) * size + origin
        self.xyz = xyz if shape is None else shape(xyz)
        cells = 2 * np.stack(np.meshgrid(*map(np.arange, div), indexing="ij"), -1).reshape(-1, 3)
        tets = []
        for perm in permutations(range(3)):
            way = np.zeros((4, 3), int)
            for s, axis in enumerate(perm):
                way[s + 1:, axis] += 2
            if np.linalg.det(way[1:].astype(float)) < 0:
                way[[1, 2]] = way[[2, 1]]
            tets.append(cells[:, None] + way)
        c = np.concatenate(tets)
        c = np.concatenate([c, np.stack([(c[:, a] + c[:, b]) // 2 for a, b in EDGES], 1)], 1)
        self.conn = (c[..., 0] * g[1] + c[..., 1]) * g[2] + c[..., 2]

    def nodes(self, axis, end):
        return self.node0 + np.flatnonzero(self.ijk[:, axis] == end * (self.g[axis] - 1))

    def faces(self, axis, end, where=lambda c: np.ones(len(c), bool)):
        """"element, Sn" lines of a side and the nodes of its faces."""
        on = self.ijk[:, axis] == end * (self.g[axis] - 1)
        lines, nodes = [], []
        for f, corners in enumerate(FACES):
            e = np.flatnonzero(on[self.conn[:, corners]].all(1))
            e = e[where(self.xyz[self.conn[e][:, corners]].mean(1))]
            lines += [f"{self.elem0 + i + 1}, S{f + 1}\n" for i in e]
            mids = [4 + k for k, (a, b) in enumerate(EDGES) if a in corners and b in corners]
            nodes.append(self.conn[e][:, mids].ravel())
        return "".join(lines), self.node0 + np.concatenate(nodes)


def ids(nodes):
    s = [str(i + 1) for i in nodes]
    return "".join(", ".join(s[i:i + 12]) + "\n" for i in range(0, len(s), 12))


def head(boxes, fixed, plastic=""):
    t = ["*NODE\n"] + [f"{b.node0 + i + 1}, {x:.12g}, {y:.12g}, {z:.12g}\n" for b in boxes for i, (x, y, z) in enumerate(b.xyz.tolist())]
    t.append("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
    t += [f"{b.elem0 + i + 1}, " + ", ".join(map(str, c)) + "\n" for b in boxes for i, c in enumerate((b.conn + b.node0 + 1).tolist())]
    t.append("*NSET, NSET=FIX\n" + ids(fixed))
    t.append(f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000., 0.3\n{plastic}*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n*BOUNDARY\nFIX, 1, 3\n")
    return "".join(t)


def cload(nodes, force):
    """The force, spread evenly over the midside nodes of the loaded faces."""
    at, n = np.unique(nodes, return_counts=True)
    return "*CLOAD\n" + "".join(f"{i + 1}, {d + 1}, {f * k / len(nodes):.12g}\n" for i, k in zip(at, n) for d, f in enumerate(force) if f is not None)


def drag_deck(mu, plastic, steps):
    """Cantilever pressed onto a pad and pulled along its axis: the contact slides towards the pull. steps: equal increments of each load step, all with the same load."""
    beam = Box((12, 3, 2), (100.0, 20.0, 8.0))
    top = lambda x: -0.05 - 1.2e-4 * (x - 50.0) ** 2
    pad = Box((8, 3, 2), (55.0, 24.0, 12.0), (50.0, -2.0, 0.0),
              lambda p: np.stack([p[:, 0], p[:, 1], p[:, 2] / 12.0 * top(p[:, 0]) - (1 - p[:, 2] / 12.0) * 12.0], 1), len(beam.xyz), len(beam.conn))
    slave, _ = beam.faces(2, 0, lambda c: c[:, 0] > 50.0)
    master, _ = pad.faces(2, 1)
    _, load = beam.faces(2, 1, lambda c: c[:, 0] > 50.0)
    _, tip = beam.faces(0, 1)
    text = head([beam, pad], np.concatenate([beam.nodes(0, 0), pad.nodes(2, 0)]), plastic)
    text += f"*SURFACE, NAME=SSLAV, TYPE=ELEMENT\n{slave}*SURFACE, NAME=SMAST, TYPE=ELEMENT\n{master}"
    text += "*SURFACE INTERACTION, NAME=SI1\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.\n" + (f"*FRICTION\n{mu}, 10000.\n" if mu else "")
    text += "*CONTACT PAIR, INTERACTION=SI1, TYPE=SURFACE TO SURFACE\nSSLAV, SMAST\n"
    body = cload(load, (None, None, -8000.0)) + cload(tip, (12000.0, None, None)).replace("*CLOAD\n", "")
    return text + "".join(f"*STEP, INC=1000\n*STATIC, DIRECT\n{1 / n}, 1.\n{body}*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n" for n in steps)


def solve(folder, deck, n_steps):
    """Von Mises stress of every node at the end of each load step."""
    folder.mkdir()
    (folder / "job.inp").write_text(deck)
    cmd = [EXE, "job.inp", "--threads", "2", "--tol", "1e-9", "--json", "job.json", "--write-vm", "job.vm"]
    r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads((folder / "job.json").read_text()), np.fromfile(folder / "job.vm").reshape(n_steps, -1)


@pytest.mark.parametrize("plastic", ["", "*PLASTIC\n150., 0.\n250., 0.05\n350., 0.2\n"], ids=["elastic", "yielding"])
def test_a_held_load_keeps_friction_and_stress(tmp_path, plastic):
    info, vm = solve(tmp_path / "held", drag_deck(0.25, plastic, (10, 50)), 2)
    assert info["increments"] >= 60
    peak = vm[0].max()
    # friction acts, and it is at its limit in places: with none and with a far higher limit the stress is another
    for name, mu in (("none", 0), ("stuck", 100.0)):
        other = solve(tmp_path / name, drag_deck(mu, plastic, (10,)), 1)[1][0]
        assert np.abs(other - vm[0]).max() > 0.01 * peak, name
    assert np.abs(vm[1] - vm[0]).max() <= 1e-4 * peak
