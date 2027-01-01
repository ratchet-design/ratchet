"""The directions a deck holds where a cylindrical support meets another support or an equation, by plain vectors: no solver runs. python app/tests/test_held_directions.py"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import connections, supports  # noqa: E402

A = np.arange(8) * np.pi / 4; X = np.array([[10 * np.cos(a), 10 * np.sin(a), z] for z in (0.0, 5.0) for a in A] + [[0.0, 0.0, 0.0]]); RIM = np.arange(17) < 8; ALL = np.arange(17) < 16; E = np.eye(3)
cyl = lambda dofs, axis="z", c=(0, 0, 0): {"dofs": dofs, "cyl": {"center": list(c), "axis": axis}}


def held(rows):  # node -> projector on what the deck holds there, in x, y, z
    Q, who, parts = supports.frames(rows, X); H = np.zeros((len(X), 3), bool)
    for p in parts:
        for q, ds in p: H[np.ix_(q, ds)] = True
    Q = np.tile(E, (len(X), 1, 1)) if Q is None else Q
    return np.einsum("nki,nk,nkj->nij", Q, H.astype(float), Q), Q, who, parts


def span(*v):  # projector on the span of vectors
    u, s, _ = np.linalg.svd(np.array(v, float).T, full_matrices=False); u = u[:, s > 1e-6]; return u @ u.T


def test_plain_supports_write_what_they_say():
    P, Q, who, parts = held([({"dofs": [1, 2]}, RIM), ({"dofs": [3]}, ALL)])
    assert (who < 0).all() and [[d for _, d in p] for p in parts] == [[[0, 1]], [[2]]] and np.allclose(P[0], np.diag([1, 1, 1])) and np.allclose(P[9], np.diag([0, 0, 1]))


def test_a_support_on_the_rim_of_a_bore_holds_x_and_not_the_radius():
    for turn in (1, -1):
        for d in range(3):
            P, *_ = held([(cyl([1]), ALL), ({"dofs": [d + 1]}, RIM)][::turn])
            for i in range(8): assert np.allclose(P[i], span([np.cos(A[i]), np.sin(A[i]), 0], E[d]), atol=1e-6), (d, i, P[i])
            for i in range(8, 16): assert np.allclose(P[i], span([np.cos(A[i - 8]), np.sin(A[i - 8]), 0]), atol=1e-6)


def test_the_axis_direction_and_all_three_stay_in_the_sets_of_the_supports():
    for ds in ([3], [1, 2, 3]):
        _, _, _, parts = held([(cyl([1, 2, 3]), ALL), ({"dofs": ds}, RIM)]); assert [d - 1 for d in ds] == parts[1][0][1] and len(parts[1]) == 1 and (parts[1][0][0] == RIM).all()
    _, Q, who, _ = held([(cyl([3]), ALL)]); assert (who < 0).all()  # along the axis alone: nothing to turn


def test_a_point_on_the_axis_is_held_across_it():
    m = np.arange(17) >= 16; P, _, who, _ = held([(cyl([1]), m)]); assert np.allclose(P[16], np.diag([1, 1, 0])) and who[16] < 0


def test_two_bores_keep_a_shared_point_in_both():
    q = np.arange(17) == 2; P, *_ = held([(cyl([1]), ALL), (cyl([1], "x"), q)])  # at (0, 10, 0) both radii are y
    assert np.allclose(P[2], span(E[1]), atol=1e-6)
    P, *_ = held([(cyl([1]), ALL), (cyl([1], "x", (0, 10, -4)), q)]); assert np.allclose(P[2], span(E[1], E[2]), atol=1e-6)  # radii y and z


def conn(Q):
    row = lambda n: np.searchsorted(np.arange(1, 18), n); c = connections.Conn.__new__(connections.Conn); c.used, c.X, c.row, c.Q = np.arange(1, 18), X, row, Q; return c


def test_an_equation_names_the_directions_of_the_node():
    Q = supports.frames([(cyl([1]), ALL)], X)[0]; c = conn(Q); U = np.random.default_rng(1).normal(size=(17, 3)); loc = np.einsum("nij,nj->ni", Q, U)
    tm = [(n, d, 0.1 * n - d) for n in range(1, 18) for d in (1, 2, 3)]; new = c.local(tm); assert len({(n, d) for n, d, _ in new}) == len(new)
    assert np.isclose(sum(k * U[n - 1, d - 1] for n, d, k in tm), sum(k * loc[n - 1, d - 1] for n, d, k in new))
    assert c.local([(900001, 1, 2.0)]) == [(900001, 1, 2.0)] and conn(None).local(tm) == tm


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
