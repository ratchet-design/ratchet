"""An increment whose plastic strain is far too coarse is thrown away and repeated shorter (NONLINEAR.md, "Increments thrown away").

Run:
    python -m pytest -q fastsolve/tests/test_step_reject.py

FASTSOLVE_EXE: the solver, instead of the one in build/. FASTSOLVE_BASELINE: an exe from before the rule; parts that do not
yield are compared with it bit for bit.
"""
import re

import numpy as np
import pytest

from test_path_solver import AUTO, BASELINE, arch_deck, beam_deck, drag_deck, solve

LONG = "0.5, 1., 1e-5, 0.6"  # the first increment ends far beyond first yield (0.5 as the largest too would be a length set by the deck)
FINE = "0.01, 1., 1e-5, 0.01"
LIMIT = 2e-3  # FS_PLASTIC_LIMIT when nothing is set


@pytest.fixture(scope="module")
def beam(tmp_path_factory):
    folder, deck = tmp_path_factory.mktemp("reject"), beam_deck((12, 2, 2))[0]
    with pytest.MonkeyPatch.context() as env:
        fine = solve(folder / "fine", deck.replace(AUTO, FINE))
        env.setenv("FS_PLASTIC_REJECT", "0")
        kept = solve(folder / "kept", deck.replace(AUTO, LONG))
    return deck, fine, kept


def peeq_off(run, fine):
    return abs(run.ends["peeq_max"][0] / fine.ends["peeq_max"][0] - 1.0)


@pytest.mark.parametrize("early", ["0", "1"])
def test_oversized_first_yield_is_repeated(tmp_path, monkeypatch, beam, early):
    deck, fine, kept = beam
    assert kept.json["step_rejects"] == 0
    assert kept.info["plastic_err"].max() > 2 * LIMIT  # there is something to throw away
    monkeypatch.setenv("FS_PLASTIC_EARLY", early)
    monkeypatch.setenv("FS_NL_TRACE", "1")  # for the lines below
    got = solve(tmp_path, deck.replace(AUTO, LONG))
    assert got.json["step_rejects"] > 0
    assert (got.json["step_rejects_early"] > 0) == (early == "1")
    assert got.json["cutbacks"] == 0  # nothing failed: no cutback is counted
    assert got.info["plastic_err"].max() <= 2 * LIMIT
    assert peeq_off(got, fine) < 0.5 * peeq_off(kept, fine)
    # the lengths of the log follow the rule
    seen = re.findall(r"thrown away, .*? ([\d.e+-]+) of ([\d.e+-]+) allowed -> dt=([\d.e+-]+) \(from ([\d.e+-]+)\)", got.log)
    assert len(seen) == got.json["step_rejects"]
    for e, limit, to, dt in (map(float, row) for row in seen):
        assert limit == pytest.approx(LIMIT)
        assert to == pytest.approx(max(dt / 10, 0.9 * dt * np.sqrt(limit / e)), rel=2e-2)


def test_a_length_set_by_the_deck_stays(tmp_path, beam):
    deck = beam[0].replace("*STATIC\n" + AUTO, "*STATIC, DIRECT\n0.5, 1.")
    assert "DIRECT" in deck
    got = solve(tmp_path, deck)
    assert got.json["step_rejects"] == 0 and got.json["increments"] == 4


def test_the_smallest_length_stays(tmp_path, beam):
    got = solve(tmp_path, beam[0].replace(AUTO, "0.5, 1., 0.5, 0.6"))
    assert got.json["step_rejects"] == 0 and got.json["increments"] == 4


@pytest.mark.parametrize("name", ["bent", "far from yield", "contact"])
def test_no_yielding_no_change(tmp_path, monkeypatch, name):
    deck = {"bent": arch_deck((20, 2, 2))[0], "far from yield": beam_deck((10, 2, 2))[0].replace("250., 0.\n350., 0.05\n450., 0.2", "9000., 0.\n9900., 0.05"),
            "contact": drag_deck((12, 3, 2), (8, 3, 2))[0]}[name]
    got = solve(tmp_path / "on", deck)
    monkeypatch.setenv("FS_PLASTIC_REJECT", "0")
    off = solve(tmp_path / "off", deck)
    assert got.raw == off.raw and got.json["newton_iters"] == off.json["newton_iters"]
    if BASELINE:
        old = solve(tmp_path / "old", deck, exe=BASELINE)
        assert old.raw == got.raw
        for k in ("increments", "cutbacks", "newton_iters", "iters", "rel_res"):
            assert old.json[k] == got.json[k], k
