"""A yielding beam over a pad with a gap: the first Newton step throws it far into the pad.

Run:
    python -m pytest -q fastsolve/tests/test_h3_slam_guard.py

FASTSOLVE_EXE: the solver, instead of the one in build/.
"""
import pytest

from test_path_solver import AUTO, drag_deck, solve

ONE = "*STATIC, DIRECT\n1., 1."  # one increment, set by the deck: the first touch of a pair with friction would split a length of the solver
SHARE = {"5 %": 0.05, "10 %": 0.10}  # of the load of drag_deck, in one increment


@pytest.mark.parametrize("share", SHARE)
def test_first_touch_of_a_yielding_part(tmp_path, share):
    """Before the guard worked on yielding parts too: 9 increments, 5 cutbacks and 110 Newton steps for 5 %, 12, 6 and 135 for 10 %."""
    text = drag_deck((30, 7, 3), (16, 8, 4), plastic="*PLASTIC\n60., 0.\n110., 0.05\n")[0].replace("*STATIC\n" + AUTO, ONE)
    assert "DIRECT" in text
    front, loads = text.split("*CLOAD\n")
    loads, back = loads.split("*NODE FILE")
    rows = [line.split(",") for line in loads.splitlines()]
    text = front + "*CLOAD\n" + "".join(f"{n},{d}, {float(f) * SHARE[share]:.12g}\n" for n, d, f in rows) + "*NODE FILE" + back
    job = solve(tmp_path, text, path=False).json
    assert job["cutbacks"] == 0
    assert job["increments"] == 1
    assert job["newton_iters"] <= 25
