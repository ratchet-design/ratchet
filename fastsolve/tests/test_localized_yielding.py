"""A small yield zone in a large elastic part: automatic increments against fine ones, node by node (NONLINEAR.md, sections 10, 11 and 13).

Run:
    python -m pytest -q fastsolve/tests/test_localized_yielding.py

FASTSOLVE_EXE: the solver, instead of the one in build/.
"""
import json
import subprocess

import numpy as np
import pytest

from test_app_decks import read_res
from test_path_solver import AUTO, EXE, Box, cload, head, step

STEEL = "*PLASTIC\n{0:g}, 0.\n{1:g}, 0.02\n{2:g}, 0.2\n"


def arch_on_block():
    """An arched strip pressed on an elastic block and pushed sideways, back and forth again: the contact widens while it slides,
    and the strip yields next to it."""
    arch = Box((24, 4, 2), (80.0, 20.0, 1.0), (-40.0, -10.0, 0.0),
               lambda p: np.stack([p[:, 0], p[:, 1], 0.03 + p[:, 0] ** 2 / 100.0 + p[:, 2] * (8.0 - abs(p[:, 0]) / 8.0)], 1))
    block = Box((12, 5, 3), (44.0, 26.0, 12.0), (-22.0, -13.0, -12.0), None, len(arch.xyz), len(arch.conn))
    slave, _ = arch.faces(2, 0, lambda c: abs(c[:, 0]) < 18.0)
    master, _ = block.faces(2, 1)
    _, top = arch.faces(2, 1, lambda c: abs(c[:, 0]) < 9.0)
    n = len(arch.conn)
    text = head([arch, block], np.concatenate([arch.nodes(0, 0), block.nodes(2, 0)]), STEEL.format(150.0, 180.0, 240.0))
    text = text.replace("*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n", f"*MATERIAL, NAME=ELASTIC\n*ELASTIC\n210000., 0.3\n*ELSET, ELSET=ARCH, GENERATE\n1, {n}, 1\n"
                        f"*ELSET, ELSET=BLOCK, GENERATE\n{n + 1}, {n + len(block.conn)}, 1\n*SOLID SECTION, ELSET=ARCH, MATERIAL=STEEL\n*SOLID SECTION, ELSET=BLOCK, MATERIAL=ELASTIC\n")
    text += f"*SURFACE, NAME=SSLAV, TYPE=ELEMENT\n{slave}*SURFACE, NAME=SMAST, TYPE=ELEMENT\n{master}*SURFACE INTERACTION, NAME=SI1\n"
    text += "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n50000.\n*FRICTION\n0.5, 10000.\n*CONTACT PAIR, INTERACTION=SI1, TYPE=SURFACE TO SURFACE\nSSLAV, SMAST\n"
    return text + "".join(step(cload(top, (x, 2000.0, -9000.0))) for x in (3000.0, -1500.0, 3000.0))


def notched_beam(nlgeom):
    """A grooved cantilever bent both ways: only the groove yields, about a hundredth of the nodes."""
    def groove(p):
        x = p[:, 0] / 100.0 - 0.3
        x = 30.0 + 100.0 * x * (0.25 + 0.75 * np.where(x > 0, x / 0.7, -x / 0.3))
        return np.stack([x, p[:, 1], p[:, 2] * (1.0 - 0.35 * np.exp(-((x - 30.0) / 3.0) ** 2))], 1)
    beam = Box((36, 4, 4), (100.0, 20.0, 10.0), shape=groove)
    _, tip = beam.faces(0, 1)
    text = head([beam], beam.nodes(0, 0), STEEL.format(250.0, 300.0, 400.0))
    return text + step(cload(tip, (None, 400.0, -500.0)), nlgeom=nlgeom)


def solve(folder, deck):
    """Von Mises stress and plastic strain at the nodes at the end of every step, and the numbers of the run."""
    folder.mkdir()
    (folder / "job.inp").write_text(deck.replace("*EL FILE\nS\n", "*EL FILE\nS, PEEQ\n"))
    (folder / "job.json").write_text(json.dumps({"format": 1, "deck": "job.inp", "result": "job.res", "must": ["displacement", "stress"], "want": ["plastic_strain"], "threads": 4}))
    r = subprocess.run([str(EXE), "--job", "job.json", "--json", "out.json"], cwd=folder, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    fields = {}
    for (field, k, _), v in read_res(folder / "job.res").items():
        if field not in ("stress", "plastic_strain"):
            continue
        a = np.array([np.atleast_1d(v[node]) for node in sorted(v)], float)
        if field == "stress":
            a = np.sqrt(0.5 * ((a[:, 0] - a[:, 1]) ** 2 + (a[:, 1] - a[:, 2]) ** 2 + (a[:, 2] - a[:, 0]) ** 2) + 3.0 * (a[:, 3:] ** 2).sum(1))
        fields[field, k] = a.ravel()
    return fields, json.loads((folder / "out.json").read_text())


DECKS = {"arch": (arch_on_block, "0.0005, 1., 1e-7, 0.02"),  # that short a start for the first touch, which is the hard part
         "notch": (lambda: notched_beam(False), "0.02, 1., 1e-7, 0.02"), "notch, large displacements": (lambda: notched_beam(True), "0.02, 1., 1e-7, 0.02")}


@pytest.fixture(scope="module")
def fine(tmp_path_factory):
    done = {}

    def run(name):
        if name not in done:
            deck, static = DECKS[name][0](), DECKS[name][1]
            done[name] = deck, solve(tmp_path_factory.mktemp("fine") / "run", deck.replace(AUTO, static))[0]
        return done[name]
    return run


# share: of the nodes within 1 % of the largest value. A length that the deck sets keeps the error of that length, which shrinks with it
@pytest.mark.parametrize("name, static, most, share", [("arch", AUTO, 20, 0.999), ("arch", "0.1, 1., 1e-7, 0.1", 30, 0.995), ("notch", AUTO, 10, 0.999), ("notch, large displacements", AUTO, 10, 0.999)],
                         ids=["arch", "arch, length set by the deck", "notch", "notch, large displacements"])
def test_as_with_fine_increments(tmp_path, fine, name, static, most, share):
    deck, ref = fine(name)
    assert 0.003 < (ref["plastic_strain", 1] > 0.0).mean() < 0.05  # a small yield zone
    got, run = solve(tmp_path / "run", deck.replace(AUTO, static))
    assert run["increments"] <= most  # and that without many more of them
    assert sorted(got) == sorted(ref)
    for key in ref:
        off = np.abs(got[key] - ref[key]) / ref[key].max()
        assert (off <= 0.01).mean() >= share, f"{key}: {(off > 0.01).sum()} of {len(off)} nodes over 1 % of the largest value, at most {off.max():.2%}"
