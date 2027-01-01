"""Paths of the nonlinear solver: --write-path, --init-du, --init-du-coarse, --init-du-force, --init-du-every, --ladder and --check-init-du (NONLINEAR.md, "Starts from a coarse path").

Run:
    python -m pytest -q fastsolve/tests/test_path_solver.py

FASTSOLVE_EXE: the solver, instead of the one in build/. FASTSOLVE_BASELINE: an exe from before the switches; with it the results without switches are compared bit for bit.
FASTSOLVE_BASELINE_DU: an exe from before --init-du-every; with it a run with --init-du alone is compared bit for bit.
"""
import json
import os
import re
import subprocess
from itertools import permutations

import numpy as np
import pytest

EXE = os.environ.get("FASTSOLVE_EXE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "fastsolve.exe" if os.name == "nt" else "fastsolve")
BASELINE = os.environ.get("FASTSOLVE_BASELINE")
BASELINE_DU = os.environ.get("FASTSOLVE_BASELINE_DU")
LIMIT = 0.005  # largest error of every test, as a share of the largest value
INFO = np.dtype([("step", "<i4"), ("inc", "<i4"), ("t", "<f8"), ("t_end", "<f8"), ("lam", "<f8"), ("n_yielded", "<i4"), ("peeq_max", "<f8"),
                 ("peeq_l2", "<f8"), ("plastic_err", "<f8"), ("n_active", "<i4"), ("n_slip", "<i4"), ("fn", "<f8"), ("ft", "<f8")])
EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
FACES = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
AUTO = "0.1, 1., 1e-5, 0.5"
EQUAL = "0.1, 1., 1e-5, 0.1"


# ---------------------------------------------------------------- meshes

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

    def carry(self, u, fine):
        """Displacements (..., N, 3) of this mesh on the nodes of a finer one of the same box, quadratic within the cells."""
        out = u[..., self.node0:self.node0 + len(self.ijk), :].reshape(*u.shape[:-2], *self.g, 3)
        for axis in range(3):
            x = np.linspace(0.0, self.div[axis], fine.g[axis])
            cell = np.minimum(x.astype(int), self.div[axis] - 1)
            s = 2.0 * (x - cell)  # 0..2 within the cell
            A = np.zeros((len(x), self.g[axis]))
            for k, w in enumerate([(s - 1) * (s - 2) / 2, s * (2 - s), s * (s - 1) / 2]):
                A[np.arange(len(x)), 2 * cell + k] += w
            out = np.moveaxis(np.tensordot(A, np.moveaxis(out, -4 + axis, 0), 1), 0, -4 + axis)
        return out.reshape(*u.shape[:-2], -1, 3)


def carry_path(coarse, fine, u):
    return np.concatenate([c.carry(u, f) for c, f in zip(coarse, fine)], -2)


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


def step(body, static=AUTO, nlgeom=False):
    return f"*STEP{', NLGEOM' if nlgeom else ''}, INC=1000\n*STATIC\n{static}\n{body}*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"


def beam_deck(div):
    """Cantilever bent past yield, then unloaded."""
    b = Box(div, (60.0, 8.0, 8.0))
    _, tip = b.faces(0, 1)
    text = head([b], b.nodes(0, 0), "*PLASTIC\n250., 0.\n350., 0.05\n450., 0.2\n")
    return text + step(cload(tip, (None, None, -600.0))) + step(cload(tip, (None, None, 0.0))), [b]


def drag_deck(div_beam, div_pad, mu=0.25, moved=False, plastic="", flat=False):
    """Cantilever pressed onto a pad and pulled along its axis: the contact slides towards the pull. flat: a pad with plane sides."""
    beam = Box(div_beam, (100.0, 20.0, 8.0))
    top = lambda x: -0.05 - (0.0 if flat else 1.2e-4) * (x - 50.0) ** 2
    pad = Box(div_pad, (55.0, 24.0, 12.0), (50.0, -2.0, 0.0),
              lambda p: np.stack([p[:, 0], p[:, 1], p[:, 2] / 12.0 * top(p[:, 0]) - (1 - p[:, 2] / 12.0) * 12.0], 1), len(beam.xyz), len(beam.conn))
    slave, _ = beam.faces(2, 0, lambda c: c[:, 0] > 50.0)
    master, _ = pad.faces(2, 1)
    _, load = beam.faces(2, 1, lambda c: c[:, 0] > 50.0)
    _, tip = beam.faces(0, 1)
    text = head([beam, pad], np.concatenate([beam.nodes(0, 0), pad.nodes(2, 0)]), plastic)
    text += f"*SURFACE, NAME=SSLAV, TYPE=ELEMENT\n{slave}*SURFACE, NAME=SMAST, TYPE=ELEMENT\n{master}"
    text += "*SURFACE INTERACTION, NAME=SI1\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.\n" + (f"*FRICTION\n{mu}, 10000.\n" if mu else "")
    text += "*CONTACT PAIR, INTERACTION=SI1, TYPE=SURFACE TO SURFACE\nSSLAV, SMAST\n"
    if moved:
        return text + "*NSET, NSET=TIP\n" + ids(beam.nodes(0, 1)) + step("*BOUNDARY\nTIP, 1, 1, 0.05\nTIP, 3, 3, -0.3\n"), [beam, pad]
    return text + step(cload(load, (None, None, -8000.0)) + cload(tip, (12000.0, None, None)).replace("*CLOAD\n", "")), [beam, pad]


def arch_deck(div, over=False):
    """Shallow arch, both ends held, 2000 N on its middle: 1.40 mm down. over: the crown is pushed through first and let go
    under the same load, which leaves the other equilibrium, 12.40 mm down."""
    b = Box(div, (100.0, 10.0, 2.0), (0.0, -5.0, 0.0), lambda p: np.stack([p[:, 0], p[:, 1], p[:, 2] + 8.0 * 4 * p[:, 0] * (100.0 - p[:, 0]) / 1e4], 1))
    _, mid = b.faces(2, 1, lambda c: abs(c[:, 0] - 50.0) < 10.0)
    ends = np.concatenate([b.nodes(0, 0), b.nodes(0, 1)])
    load = cload(mid, (None, None, -2000.0))
    if not over:
        return head([b], ends) + step(load, nlgeom=True), [b]
    crown = np.flatnonzero((b.ijk[:, 0] == b.div[0]) & (b.ijk[:, 2] == 2 * b.div[2]))
    return (head([b], ends) + "*NSET, NSET=CROWN\n" + ids(crown) + step(load + "*BOUNDARY\nCROWN, 3, 3, -17.\n", "0.05, 1., 1e-5, 0.1", True)
            + step("*BOUNDARY, OP=NEW\nFIX, 1, 3\n" + load, nlgeom=True)), [b]


# ---------------------------------------------------------------- runs

class Run:
    pass


def write_path(file, info, u, n_steps, contact=0, plastic=0):
    r = np.empty(len(info), np.dtype([("info", INFO), ("u", "<f8", u.shape[1:])]))
    r["info"], r["u"] = info, u
    file.write_bytes(b"FSPATH01" + np.array([u.shape[1], n_steps, contact, plastic], "<i4").tobytes() + r.tobytes())
    return file


def solve(folder, deck, *args, exe=EXE, path=True):
    folder.mkdir(exist_ok=True)
    (folder / "job.inp").write_text(deck)
    cmd = [str(exe), "job.inp", "--threads", "2", "--json", "job.json", "--write-u", "job.u", "--write-vm", "job.vm"]
    r = subprocess.run(cmd + (["--write-path", "job.path"] if path else []) + list(map(str, args)), cwd=folder, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    o = Run()
    o.log = r.stderr
    o.json, o.raw = json.loads((folder / "job.json").read_text()), ((folder / "job.u").read_bytes(), (folder / "job.vm").read_bytes())
    if path:
        data = (folder / "job.path").read_bytes()
        assert data[:8] == b"FSPATH01"
        n, o.n_steps = np.frombuffer(data, "<i4", 2, 8)
        rec = np.frombuffer(data, np.dtype([("info", INFO), ("u", "<f8", (n, 3))]), offset=24)
        o.info, o.path = rec["info"], rec["u"]
        ends = [np.flatnonzero(o.info["step"] == s)[-1] for s in range(o.n_steps)]
        o.ends, o.u = o.info[ends], o.path[ends]  # the end of every step
        o.vm = np.frombuffer(o.raw[1], "<f8").reshape(-1, n)
    return o


def close(got, ref, what, limit=LIMIT):
    err = np.abs(np.asarray(got) - ref).max() / np.abs(ref).max()
    assert err <= limit, f"{what}: {err:.3%} off"


# ---------------------------------------------------------------- tests

def test_switches_off_bit_identical(tmp_path, monkeypatch):
    """Without the switches nothing changes, and writing the path does not either."""
    for name, deck in (("plastic", beam_deck((10, 2, 2))[0]), ("friction", drag_deck((12, 3, 2), (8, 3, 2))[0]), ("arch", arch_deck((20, 2, 2))[0])):
        # Increments whose plastic strain is too coarse are thrown away by default now, which changes a yielding run on purpose.
        # Without that it has to have the bits of the baseline, which leaves the path switches as the only thing tested here
        if name == "plastic":
            monkeypatch.setenv("FS_PLASTIC_REJECT", "0")
        else:
            monkeypatch.delenv("FS_PLASTIC_REJECT", raising=False)
        plain = solve(tmp_path / name, deck, path=False)
        written = solve(tmp_path / name, deck)
        assert plain.raw == written.raw, name
        assert plain.json["newton_iters"] == written.json["newton_iters"]
        assert "du_used_incs" not in plain.json
        assert len(written.info) == written.json["increments"]
        if BASELINE:
            assert solve(tmp_path / name, deck, exe=BASELINE, path=False).raw == plain.raw, f"{name}: not the bits of {BASELINE}"


@pytest.mark.parametrize("kind", ["coarse", "perturbed"])
def test_plasticity_path_and_unloading(tmp_path, kind):
    """The start does not touch the plastic strain: it stays that of the fine mesh, through the unloading too."""
    # equal increments: with automatic ones the two runs cut the load differently, which alone moves peeq_max by 0.7 %
    deck, fine = beam_deck((20, 4, 4))
    deck = deck.replace(AUTO, EQUAL)
    assert deck.count(EQUAL) == 2
    normal = solve(tmp_path / "normal", deck)
    assert normal.ends["peeq_max"][0] > 1e-3 and normal.ends["n_yielded"][0] > 0
    if kind == "coarse":
        text, coarse = beam_deck((10, 2, 2))
        c = solve(tmp_path / "coarse", text.replace(AUTO, EQUAL))
        info, u = c.info, carry_path(coarse, fine, c.path)
    else:
        info, u = normal.info, normal.path * (1.0 + 0.02 * np.sin(np.arange(len(normal.info))))[:, None, None]
    got = solve(tmp_path / "du", deck, "--init-du-force", "--init-du", write_path(tmp_path / "in.path", info, u, 2, plastic=1))
    assert got.json["du_used_incs"] + got.json["du_rejected_res"] > 0
    close(got.u[0], normal.u[0], "displacement under load")
    close(got.u[1] - normal.u[1] + normal.u[0], normal.u[0], "displacement left after unloading")
    close(got.vm.max(1), normal.vm.max(1), "peak stress")
    close(got.ends["peeq_max"], normal.ends["peeq_max"], "largest plastic strain")
    close(got.ends["peeq_l2"], normal.ends["peeq_l2"], "plastic strain")
    # unloading adds none
    assert got.ends["peeq_max"][1] == pytest.approx(got.ends["peeq_max"][0], rel=1e-9)


def test_friction_slip_direction_and_force(tmp_path):
    deck, fine = drag_deck((24, 6, 4), (16, 6, 4))
    text, coarse = drag_deck((12, 3, 2), (8, 3, 2))
    normal, c = solve(tmp_path / "normal", deck), solve(tmp_path / "coarse", text)
    assert normal.ends["n_slip"][0] > 0
    got = solve(tmp_path / "du", deck, "--init-du-force", "--init-du", write_path(tmp_path / "in.path", c.info, carry_path(coarse, fine, c.path), 1, contact=1))
    assert got.json["du_used_incs"] > 0 and not got.json["du_dropped"]
    close(got.u, normal.u, "displacement")
    close(got.vm.max(1), normal.vm.max(1), "peak stress")
    close(got.ends["fn"], normal.ends["fn"], "normal force")
    close(got.ends["ft"], normal.ends["ft"], "friction force")
    # every node of the sliding side moves the same way along the pull (both ways occur: the beam bends)
    x, y = normal.u[0][fine[0].nodes(2, 0), 0], got.u[0][fine[0].nodes(2, 0), 0]
    clear = abs(x) > 0.01 * abs(x).max()
    assert clear.any() and (np.sign(x[clear]) == np.sign(y[clear])).all()
    assert got.json["newton_iters"] < normal.json["newton_iters"]


def test_friction_noisy_path_falls_back(tmp_path):
    deck, _ = drag_deck((12, 3, 2), (8, 3, 2))
    normal = solve(tmp_path / "normal", deck)
    noise = np.random.default_rng(1).uniform(-1.0, 1.0, normal.path.shape)
    got = solve(tmp_path / "du", deck, "--init-du-force", "--init-du", write_path(tmp_path / "in.path", normal.info, normal.path + noise, 1, contact=1))
    assert got.json["du_rejected_res"] + got.json["du_rejected_div"] > 0
    assert got.json["du_pauses"] >= 1 or got.json["du_dropped_steps"] == 1
    assert got.json["init_du_followed"] is False
    # a start that goes nowhere is given up after a few iterations
    assert got.json["newton_iters"] <= normal.json["newton_iters"] + 6 * got.json["du_rejected_div"] + 6
    close(got.u, normal.u, "displacement")
    close(got.vm.max(1), normal.vm.max(1), "peak stress")
    close(got.ends["fn"], normal.ends["fn"], "normal force")


def test_increments_end_where_the_path_knows(tmp_path):
    """Between two increments of the path there is only a line: the fine increments end on its own times, longer ones too."""
    deck, fine = drag_deck((24, 6, 4), (16, 6, 4))
    text, coarse = drag_deck((12, 3, 2), (8, 3, 2))
    c = solve(tmp_path / "coarse", text.replace(AUTO, "0.07, 1., 1e-5, 0.07"))
    pick = [i for i, t in enumerate(c.info["t"]) if i % 2 == 0 or t == 1.0]
    got = solve(tmp_path / "du", deck, "--init-du-force", "--init-du", write_path(tmp_path / "in.path", c.info[pick], carry_path(coarse, fine, c.path)[pick], 1, contact=1))
    assert got.json["du_used_incs"] == got.json["increments"] and got.json["du_rejected_div"] == got.json["cutbacks"] == 0
    t = got.info["t"]
    off = np.abs(t[:, None] - c.info["t"][pick]).min(1)
    assert (off[1:] < 1e-9).all(), t  # the first increment is the one the deck sets
    normal = solve(tmp_path / "normal", deck)
    close(got.u, normal.u, "displacement")
    close(got.ends["fn"], normal.ends["fn"], "normal force")


def stops(run, times):
    """How many of the times are the end of an increment."""
    return sum(bool((np.abs(run.info["t"] - t) < 1e-9).any()) for t in times)


def test_every_saved_time_is_a_stop(tmp_path):
    """A path of 16 increments: the length at hand spans several of them. --init-du-every ends an increment on each one."""
    deck, _ = drag_deck((12, 3, 2), (8, 3, 2))
    dense = solve(tmp_path / "dense", deck.replace(AUTO, "0.0625, 1., 1e-5, 0.0625"))
    t = dense.info["t"]
    assert len(t) == 16
    start = ["--init-du-force", "--init-du", tmp_path / "dense" / "job.path"]
    deck = deck.replace(AUTO, "0.25, 1., 1e-5, 0.5")
    some = solve(tmp_path / "some", deck, *start)
    assert some.json["increments"] <= 8 and stops(some, t) <= 8, some.info["t"]
    if BASELINE_DU:
        old = solve(tmp_path / "old", deck, *start, exe=BASELINE_DU)
        assert old.raw == some.raw and (tmp_path / "old" / "job.path").read_bytes() == (tmp_path / "some" / "job.path").read_bytes()
        assert old.json.keys() == some.json.keys()
        for k in ("increments", "cutbacks", "newton_iters", "iters", "du_used_incs", "du_rejected_res", "du_rejected_div", "rel_res"):
            assert old.json[k] == some.json[k], k
    got = solve(tmp_path / "every", deck, *start, "--init-du-every")
    assert got.json["increments"] == 16 and got.json["cutbacks"] == 0
    np.testing.assert_allclose(got.info["t"], t, rtol=0, atol=1e-9)
    close(got.u, dense.u, "displacement")
    close(got.vm.max(1), dense.vm.max(1), "peak stress")
    close(got.ends["fn"], dense.ends["fn"], "normal force")
    close(got.ends["ft"], dense.ends["ft"], "friction force")


def test_every_saved_time_with_a_smaller_largest_increment(tmp_path):
    """Saved times further apart than the largest increment of the deck: it holds, and they are met by a later increment."""
    deck, _ = drag_deck((12, 3, 2), (8, 3, 2))
    dense = solve(tmp_path / "dense", deck.replace(AUTO, "0.0625, 1., 1e-5, 0.0625"))
    pick = [4, 9, 15]
    file = write_path(tmp_path / "in.path", dense.info[pick], dense.path[pick], 1, contact=1)
    got = solve(tmp_path / "every", deck.replace(AUTO, "0.1, 1., 1e-5, 0.15"), "--init-du-force", "--init-du", file, "--init-du-every")
    assert stops(got, dense.info["t"][pick]) == 3, got.info["t"]
    assert np.diff(got.info["t"], prepend=0.0).max() <= 0.15 + 1e-9
    close(got.u, dense.u, "displacement")


def test_every_saved_time_where_the_path_fails(tmp_path):
    """Starts that are refused, the pauses after them and a path that is dropped do not take the stops away."""
    deck, _ = drag_deck((12, 3, 2), (8, 3, 2))
    dense = solve(tmp_path / "dense", deck.replace(AUTO, "0.0625, 1., 1e-5, 0.0625"))
    noise = np.random.default_rng(1).uniform(-1.0, 1.0, dense.path.shape)
    file = write_path(tmp_path / "in.path", dense.info, dense.path + noise, 1, contact=1)
    got = solve(tmp_path / "every", deck.replace(AUTO, "0.25, 1., 1e-5, 0.5"), "--init-du-force", "--init-du", file, "--init-du-every")
    assert got.json["du_pauses"] >= 1 and got.json["du_dropped"]
    assert stops(got, dense.info["t"]) == 16, got.info["t"]
    close(got.u, dense.u, "displacement")


def test_every_saved_time_after_cutbacks(tmp_path):
    """The step of test_two_cutbacks_drop_the_path_for_the_step: increments between saved times are cut, and all are still met."""
    deck, (beam, _) = drag_deck((12, 3, 2), (8, 3, 2), mu=0.5)
    turn = cload(beam.faces(0, 1)[1], (0.0, 12000.0, None))
    fine = solve(tmp_path / "fine", deck.replace(AUTO, EQUAL) + step(turn, "0.0625, 1., 1e-5, 0.0625"))
    second = np.flatnonzero(fine.info["step"] == 1)
    pick = np.r_[np.flatnonzero(fine.info["step"] == 0), second[[7, 15]]]
    file = write_path(tmp_path / "in.path", fine.info[pick], fine.path[pick], 2, contact=1)
    got = solve(tmp_path / "every", deck + step(turn, "1., 1., 1e-5, 1."), "--init-du-force", "--init-du", file, "--init-du-every")
    assert got.json["cutbacks_per_step"][1] >= 1
    for i in pick:
        assert (np.abs(got.info["t"][got.info["step"] == fine.info["step"][i]] - fine.info["t"][i]) < 1e-9).any(), fine.info[i]
    close(got.u, fine.u, "displacement")


def test_every_saved_time_with_the_ladder(tmp_path):
    decks = [drag_deck(*d, flat=True)[0] for d in (((8, 2, 1), (5, 2, 1)), ((12, 3, 2), (8, 3, 2)))]
    c = solve(tmp_path / "coarse", decks[0].replace(AUTO, "0.0625, 1., 1e-5, 0.0625"))
    ladder = ["--ladder-tol", "1e-6", "--ladder", tmp_path / "coarse" / "job.inp"]
    some = solve(tmp_path / "some", decks[1], *ladder)
    got = solve(tmp_path / "every", decks[1], *ladder, "--init-du-every")
    n = len(c.info)
    assert some.json["ladder"][0]["increments"] == got.json["ladder"][0]["increments"] == n
    assert stops(some, c.info["t"]) < n
    np.testing.assert_allclose(got.info["t"], c.info["t"], rtol=0, atol=1e-9)
    # three meshes: the switch reaches the middle one too
    three = solve(tmp_path / "three", decks[1], "--ladder-tol", "1e-6", "--ladder", f"{tmp_path / 'coarse' / 'job.inp'},{tmp_path / 'some' / 'job.inp'}", "--init-du-every")
    assert [r["increments"] for r in three.json["ladder"]] == [n, n] and three.json["increments"] == n


def test_yielding_beam_keeps_the_path(tmp_path):
    """The beam slides and yields through. A line across that made two starts fail, and the path was dropped."""
    law = "*PLASTIC\n100., 0.\n200., 0.05\n"
    deck, fine = drag_deck((24, 6, 4), (16, 6, 4), plastic=law)
    text, coarse = drag_deck((12, 3, 2), (8, 3, 2), plastic=law)
    normal, c = solve(tmp_path / "normal", deck), solve(tmp_path / "coarse", text)
    small = solve(tmp_path / "small", deck.replace(AUTO, "0.025, 1., 1e-5, 0.025"))
    assert small.ends["peeq_max"][0] > 1e-4
    got = solve(tmp_path / "du", deck, "--init-du-force", "--init-du", write_path(tmp_path / "in.path", c.info, carry_path(coarse, fine, c.path), 1, contact=1, plastic=1))
    assert not got.json["du_dropped"] and got.json["du_pauses"] == 0 and got.json["init_du_followed"] is True
    assert got.json["newton_iters"] < normal.json["newton_iters"]
    close(got.u, small.u, "displacement")
    close(got.ends["fn"], small.ends["fn"], "normal force")
    close(got.ends["peeq_max"], small.ends["peeq_max"], "largest plastic strain", 0.03)


def test_path_is_tried_again_after_a_pause(tmp_path):
    """A path that is wrong at the beginning only: two starts fail, a pause, and the good rest is used."""
    deck, _ = drag_deck((12, 3, 2), (8, 3, 2))
    deck = deck.replace(AUTO, "0.05, 1., 1e-5, 0.05")
    normal = solve(tmp_path / "normal", deck)
    u = np.array(normal.path)
    bad = normal.info["t"] < 0.22
    u[bad] += np.random.default_rng(1).uniform(-1.0, 1.0, u[bad].shape)
    got = solve(tmp_path / "du", deck, "--init-du-force", "--init-du", write_path(tmp_path / "in.path", normal.info, u, 1, contact=1))
    j = got.json
    assert j["du_rejected_res"] + j["du_rejected_div"] >= 2 and j["du_pauses"] >= 1 and not j["du_dropped"]
    assert j["du_used_incs"] - j["du_rejected_div"] >= 8, "the good part of the path was not used"
    close(got.u, normal.u, "displacement")
    close(got.vm.max(1), normal.vm.max(1), "peak stress")


def test_good_normal_start_is_kept(tmp_path):
    """Where the last increments carry on well, a path that is a little off is refused: it would leave more to do."""
    deck, _ = drag_deck((12, 3, 2), (8, 3, 2))
    deck = deck.replace(AUTO, "0.05, 1., 1e-5, 0.05")
    normal = solve(tmp_path / "normal", deck)
    noise = np.random.default_rng(1).uniform(-1e-3, 1e-3, normal.path.shape)
    got = solve(tmp_path / "du", deck, "--verbose", "--init-du-force", "--init-du", write_path(tmp_path / "in.path", normal.info, normal.path + noise, 1, contact=1))
    starts = re.findall(r"start from the path, residual (\S+), normal start '(.)' (\S+): (\w+)", got.log)
    carried = [(float(c) <= 3.0 * float(n), how == "taken") for c, kind, n, how in starts if kind in "LQ"]
    assert carried and all(ok == took for ok, took in carried) and not all(took for _, took in carried), starts
    assert any(how == "taken" for _, kind, _, how in starts if kind == "0")
    close(got.u, normal.u, "displacement")
    close(got.vm.max(1), normal.vm.max(1), "peak stress")


def test_two_cutbacks_drop_the_path_for_the_step(tmp_path):
    """The pull turns sideways in a second step of one increment: it is cut for its accuracy though the path is right. After
    two cuts of increments that began from the path the rest of the step begins from the normal start."""
    deck, (beam, _) = drag_deck((12, 3, 2), (8, 3, 2), mu=0.5)
    turn = cload(beam.faces(0, 1)[1], (0.0, 12000.0, None))
    fine = solve(tmp_path / "fine", deck.replace(AUTO, EQUAL) + step(turn, "0.0625, 1., 1e-5, 0.0625"))
    deck += step(turn, "1., 1., 1e-5, 1.")
    normal = solve(tmp_path / "normal", deck)
    got = solve(tmp_path / "du", deck, "--init-du-force", "--init-du", write_path(tmp_path / "in.path", fine.info, fine.path, 2, contact=1))
    j = got.json
    assert j["du_dropped_steps"] == 1 and not j["du_dropped"] and j["du_rejected_res"] + j["du_rejected_div"] == 0
    assert j["cutbacks_per_step"][1] >= 2
    in_turn = j["du_used_incs"] - j["increments_per_step"][0] - j["cutbacks_per_step"][0]
    assert in_turn < j["increments_per_step"][1], "the path was not dropped"
    close(got.u, normal.u, "displacement")
    close(got.vm.max(1), normal.vm.max(1), "peak stress")
    close(got.ends["fn"], normal.ends["fn"], "normal force")
    close(got.ends["ft"], normal.ends["ft"], "friction force")


@pytest.fixture(scope="module")
def arch(tmp_path_factory):
    d = tmp_path_factory.mktemp("arch")
    o = Run()
    o.deck, o.fine = arch_deck((60, 6, 4))
    o.normal = solve(d / "normal", o.deck)
    o.most = lambda r: np.linalg.norm(r.u[-1], axis=1).max()
    assert o.most(o.normal) == pytest.approx(1.40, abs=0.02)
    return o


def test_snap_through_right_branch(tmp_path, arch):
    text, coarse = arch_deck((30, 3, 2))
    c = solve(tmp_path / "coarse", text)
    got = solve(tmp_path / "du", arch.deck, "--init-du-force", "--init-du", write_path(tmp_path / "in.path", c.info, carry_path(coarse, arch.fine, c.path), 1))
    close(got.u, arch.normal.u, "displacement")
    close(got.vm.max(1), arch.normal.vm.max(1), "peak stress")


@pytest.mark.parametrize("kind", ["jump", "drift"])
def test_snap_through_fallback(tmp_path, arch, kind):
    """A path that leads to the other equilibrium is refused: the answer stays the 1.40 mm, not the 12.40 mm."""
    wrong = solve(tmp_path / "wrong", arch_deck((60, 6, 4), over=True)[0])
    assert arch.most(wrong) == pytest.approx(12.40, abs=0.1)
    info, u = arch.normal.info, np.array(arch.normal.path)
    t = info["t"] / info["t_end"]
    if kind == "jump":
        u[t > 0.3] = wrong.u[-1]
    else:
        u = t[:, None, None] * wrong.u[-1]
    got = solve(tmp_path / "du", arch.deck, "--init-du-force", "--init-du", write_path(tmp_path / "in.path", info, u, 1))
    assert got.json["du_rejected_res"] + got.json["du_rejected_div"] > 0
    assert arch.most(got) < 2.0, "the other branch"
    close(got.u, arch.normal.u, "displacement")
    close(got.vm.max(1), arch.normal.vm.max(1), "peak stress")


def test_presolve_gate_decisions(tmp_path):
    large, small = ((36, 6, 4), (22, 8, 4)), ((12, 3, 2), (8, 3, 2))
    cases = {
        "force-loaded friction": (drag_deck(*large)[0], True, "friction"),
        "small": (drag_deck(*small)[0], False, "nodes"),
        "no friction": (drag_deck(*large, mu=0.0)[0], False, "no contact with friction"),
        "moved only": (drag_deck(*large, moved=True)[0], False, "force"),
        "plastic": (drag_deck(*large, plastic="*PLASTIC\n250., 0.\n350., 0.05\n")[0], False, "plastic"),
        "snap-through": (arch_deck((90, 8, 6))[0], False, "no contact with friction"),
    }
    for name, (deck, yes, why) in cases.items():
        (tmp_path / "job.inp").write_text(deck)
        r = subprocess.run([EXE, "job.inp", "--check-init-du"], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        j = json.loads(r.stdout)
        assert j["init_du_worthy"] is yes and why in j["reason"], (name, j)
        assert j["init_du_if_followed"] is (name == "plastic"), (name, j)


@pytest.mark.parametrize("kind", ["plastic", "no friction"])
def test_not_worthy_ignores_the_path(tmp_path, kind):
    """Without --init-du-force a deck that --check-init-du turns down runs the normal solve, whatever the path holds."""
    deck = beam_deck((10, 2, 2))[0] if kind == "plastic" else drag_deck((12, 3, 2), (8, 3, 2), mu=0.0)[0]
    normal = solve(tmp_path / "normal", deck)
    file = write_path(tmp_path / "in.path", normal.info, normal.path * 1.5, normal.n_steps)
    got = solve(tmp_path / "du", deck, "--init-du", file)
    assert got.json["init_du_ignored"] is True and "no contact with friction" in got.json["init_du_ignore_reason"]
    assert got.json["du_used_incs"] == 0 and got.json["newton_iters"] == normal.json["newton_iters"]
    assert got.raw == normal.raw
    forced = solve(tmp_path / "forced", deck, "--init-du-force", "--init-du", file)
    assert forced.json["init_du_ignored"] is False and "init_du_ignore_reason" not in forced.json
    assert forced.json["du_used_incs"] + forced.json["du_rejected_res"] > 0


def at_fine_nodes(coarse, fine, u):
    """Displacements (..., N, 3) of a straight-sided mesh at the nodes of a finer one, by the 10 shape functions of the
    element that holds the node (every element is tried)."""
    p = coarse.xyz[coarse.conn[:, :4]]
    lam = np.einsum("eij,nej->nei", np.linalg.inv(np.swapaxes(p[:, 1:] - p[:, :1], 1, 2)), fine.xyz[:, None] - p[:, 0])
    lam = np.concatenate([1.0 - lam.sum(-1, keepdims=True), lam], -1)
    e = lam.min(-1).argmax(1)
    lam = lam[np.arange(len(e)), e]
    assert lam.min() > -1e-9
    w = np.concatenate([lam * (2 * lam - 1), np.stack([4 * lam[:, a] * lam[:, b] for a, b in EDGES], 1)], 1)
    return np.einsum("nk,...nkd->...nd", w, u[..., coarse.conn[e], :])


def test_init_du_coarse_is_the_mapped_path(tmp_path):
    """The solver's own transfer against a path that was carried over outside of it. The tight tolerance is needed: at the
    default one a change of the path by 1e-15 already moves the answer by 1e-8."""
    deck, fine = drag_deck((18, 4, 3), (12, 4, 3), flat=True)
    text, coarse = drag_deck((12, 3, 2), (8, 3, 2), flat=True)
    c = solve(tmp_path / "coarse", text)
    u = np.concatenate([at_fine_nodes(a, b, c.path[:, a.node0:a.node0 + len(a.xyz)]) for a, b in zip(coarse, fine)], 1)
    file = write_path(tmp_path / "in.path", c.info, u, 1, contact=1)
    want = solve(tmp_path / "mapped", deck, "--tol", "1e-10", "--init-du-force", "--init-du", file)
    got = solve(tmp_path / "du", deck, "--tol", "1e-10", "--init-du-force", "--init-du", tmp_path / "coarse" / "job.path", "--init-du-coarse", tmp_path / "coarse" / "job.inp")
    assert want.json["du_used_incs"] > 0
    for k in ("du_used_incs", "increments", "newton_iters"):
        assert got.json[k] == want.json[k], k
    close(got.path, want.path, "displacement", 1e-10)
    close(got.vm, want.vm, "stress", 1e-10)
    j = got.json
    assert j["t_path_map"] == pytest.approx(j["t_path_map_read"] + j["t_path_map_search"] + j["t_path_map_apply"], rel=1e-3)
    assert "t_path_map" not in want.json


def test_ladder_is_the_same_as_one_process_per_mesh(tmp_path):
    tight = ["--tol", "1e-10"]  # as above
    decks = [drag_deck(*d, flat=True)[0] for d in (((8, 2, 1), (5, 2, 1)), ((12, 3, 2), (8, 3, 2)), ((18, 4, 3), (12, 4, 3)))]
    runs, start = [], []
    for i, deck in enumerate(decks):
        runs.append(solve(tmp_path / f"m{i}", deck, *tight, *start))
        start = ["--init-du-force", "--init-du", tmp_path / f"m{i}" / "job.path", "--init-du-coarse", tmp_path / f"m{i}" / "job.inp"]
    got = solve(tmp_path / "ladder", decks[-1], *tight, "--ladder-tol", "1e-10", "--ladder", ",".join(str(tmp_path / f"m{i}" / "job.inp") for i in range(2)))
    assert [r["newton_iters"] for r in got.json["ladder"]] == [r.json["newton_iters"] for r in runs[:-1]]
    assert got.json["newton_iters"] == runs[-1].json["newton_iters"] and got.json["du_used_incs"] > 0
    close(got.path, runs[-1].path, "displacement", 1e-10)
    close(got.vm, runs[-1].vm, "stress", 1e-10)
    normal = solve(tmp_path / "normal", decks[-1])
    close(got.u, normal.u, "displacement")
    close(got.ends["fn"], normal.ends["fn"], "normal force")


def test_coarse_switches_that_do_not_fit_are_refused(tmp_path):
    deck, _ = beam_deck((10, 2, 2))
    solve(tmp_path / "other", beam_deck((6, 2, 2))[0])
    (tmp_path / "job.inp").write_text(deck)
    path = str(tmp_path / "other" / "job.path")
    for args, why in ((["--init-du-coarse", "job.inp"], "needs --init-du"),
                      (["--init-du-every"], "--init-du-every needs --init-du or --ladder"),
                      (["--init-du-force", "--init-du", path, "--init-du-coarse", "job.inp"], "nodes"),
                      (["--ladder", "job.inp", "--init-du", path], "do not go together"),
                      (["--ladder", "none.inp"], "none.inp"),
                      (["--ladder-tol", "1e-3"], "needs --ladder")):
        r = subprocess.run([EXE, "job.inp", *args], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode != 0 and why in r.stderr, (args, r.stderr[-500:])


def test_bad_path_file_is_refused(tmp_path):
    deck, _ = drag_deck((12, 3, 2), (8, 3, 2))
    info = np.zeros(1, INFO)
    info["t"] = info["t_end"] = 1.0
    write_path(tmp_path / "in.path", info, np.zeros((1, 7, 3)), 1)
    (tmp_path / "job.inp").write_text(deck)
    r = subprocess.run([EXE, "job.inp", "--init-du-force", "--init-du", "in.path"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode != 0 and "nodes" in r.stderr
