"""The increment in which a pair with friction first carries on a yielding part is solved again in four parts (NONLINEAR.md, "The first touch with friction and yielding").

Run:
    python -m pytest -q fastsolve/tests/test_touch_split.py

FASTSOLVE_EXE: the solver, instead of the one in build/.
"""
import numpy as np
import pytest

from test_path_solver import AUTO, drag_deck, solve

YIELDS = "*PLASTIC\n250., 0.\n350., 0.05\n450., 0.2\n"


def deck(static="*STATIC\n" + AUTO, **kw):
    """The load, then the same load held in a second step."""
    text = drag_deck((12, 3, 2), (8, 3, 2), **kw)[0].replace("*STATIC\n" + AUTO, static)
    return text + text[text.index("*STEP"):]


def test_first_touch_in_four_parts(tmp_path):
    got = solve(tmp_path, deck(plastic=YIELDS))
    assert (got.json["touch_splits"], got.json["touch_false"], got.json["cutbacks"]) == (1, 0, 0)
    first, second = (got.info["t"][got.info["step"] == s] for s in (0, 1))
    assert first[:4] == pytest.approx([0.025, 0.05, 0.075, 0.1], rel=1e-12)
    assert np.diff(first)[3] > 0.026  # the length planned before is back, as far as the plastic strain allows
    assert second[0] == pytest.approx(0.1)  # the pair carried when the second step began


@pytest.mark.parametrize("other", [{"plastic": YIELDS, "mu": 0}, {}, {"plastic": YIELDS, "static": "*STATIC, DIRECT\n0.1, 1."}],
                         ids=["no friction", "no yielding", "length set by the deck"])
def test_no_split(tmp_path, other):
    got = solve(tmp_path, deck(**other))
    assert got.json["increments"] > 2 and got.ends["n_active"].min() > 0  # it touches
    assert got.json.get("touch_splits", 0) == 0
