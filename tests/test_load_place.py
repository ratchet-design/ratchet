"""A load on a part of a face: its size and its middle, against the exact shape, on meshes of every size. No solver runs. python app/tests/test_load_place.py"""
import os, sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import areas, supports  # noqa: E402

box = lambda x, y: {"box": {"x": list(x), "y": list(y)}}
circle = lambda c, r: {"cylinder": {"center": [*c, 0], "axis": "z", "radius": r, "inside": True}}
SHAPES = {  # region, area, middle
    "narrow box beside the clamp": (box((4, 11), (-1, 21)), 140, (7.5, 10)), "box": (box((10, 18), (3, 9)), 48, (14, 6)), "far box": (box((25, 32), (-1, 21)), 140, (28.5, 10)),
    "band": (box((-1, 101), (6, 10)), 400, (50, 8)), "band of 7": (box((-1, 101), (6, 13)), 700, (50, 9.5)), "circle of 6": (circle((30, 8), 3), 9 * np.pi, (30, 8)), "circle of 14": (circle((61, 9), 7), 49 * np.pi, (61, 9)),
    "ring": ({"and": [circle((61, 9), 7), {"not": circle((61, 9), 4)}]}, 33 * np.pi, (61, 9))}


def mesh(h, seed=0):  # a flat face 100 x 20 in crooked triangles of about h, as (n, 6, 3), corners first
    nx, ny = max(round(100 / h), 1), max(round(20 / h), 1); x, y = np.meshgrid(np.linspace(0, 100, nx + 1), np.linspace(0, 20, ny + 1), indexing="ij"); r = np.random.default_rng(seed)
    x[1:-1] += r.uniform(-.25, .25, x[1:-1].shape) * h; y[:, 1:-1] += r.uniform(-.25, .25, y[:, 1:-1].shape) * h; P = np.stack([x, y, np.full_like(x, 10)], -1)
    a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]; T = np.concatenate([np.stack(t, -2).reshape(-1, 3, 3) for t in ((a, b, c), (a, c, d))])
    return np.concatenate([T, (T + np.roll(T, -1, 1)) / 2], 1)


def deep(spec):
    if "and" in spec: L = [deep(x) for x in spec["and"]]; return lambda p, i, e: np.min([f(p, i, e) for f in L], axis=0)
    if "not" in spec: f = deep(spec["not"]); return lambda p, i, e: -f(p, i, -e)
    d = areas.depth_in(spec, 0); return lambda p, i, e: d(p, e)


def cut(spec, P):
    o = []; share = areas.cover(P, deep(spec), points=o); return share, tuple(np.concatenate([x[i] for x in o]) for i in range(3))


def test_size_and_middle_are_those_of_the_shape_on_every_mesh():
    for name, (spec, A, c) in SHAPES.items():
        for h in (3, 5, 8, 9, 14):
            for seed in range(3):
                P = mesh(h, seed); share, Q = cut(spec, P); F, a = supports.part_forces(P, Q, supports.size); S = (F * P).sum((0, 1))  # the nodal forces of a pull of 1 on each mm2, and their moment about the origin
                assert abs(a / A - 1) < 2e-3 and abs(F.sum() / A - 1) < 2e-3, (name, h, a, A)
                assert np.abs(S[:2] / F.sum() - c).max() < 0.02, (name, h, S / F.sum(), c)
                assert abs(share @ supports.face_forces(P, lambda x, n: np.linalg.norm(n, axis=1)[:, None] * np.ones(3))[0][:, :, 0].sum(1) / A - 1) < 2e-3


def test_a_pressure_adds_up_to_the_same_and_its_deck_forces_to_nothing():
    for spec, A, c in SHAPES.values():
        P = mesh(8); share, (at, L, w) = cut(spec, P); on = np.nonzero(share > 0)[0]; no = np.full(len(P), -1); no[on] = np.arange(len(on)); P = P[on]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) / 2; got = []
        S = SimpleNamespace(add=lambda st, ids, F, deck=False: got.append((F, deck)), _sum=lambda ids, F: (F.sum((0, 1)), np.cross(P, F).sum((0, 1)), float(np.linalg.norm(F, axis=2).sum())))
        F, M, _, a = supports.Supports.pressure_cut(S, None, SimpleNamespace(ids=None, P=P, v=n, share=share[on], Q=(no[at], L, w)), 2.0)
        assert abs(F[2] / (-2 * A) - 1) < 2e-3 and abs(a / A - 1) < 2e-3 and np.abs(M - np.cross([*c, 10], F)).max() < 0.05 * abs(F[2])
        assert [d for _, d in got] == [False, True] and np.abs(got[1][0].sum((0, 1))).max() < 1e-3 * A and np.allclose(got[0][0] + got[1][0], sum(f for f, _ in got))


def test_a_force_by_area_on_a_round_wall_keeps_its_middle():
    k = 24; t = np.linspace(0, 2 * np.pi, k + 1); z = np.linspace(0, 30, 7); R = 10; pt = lambda a, z: np.stack([R * np.cos(a), R * np.sin(a), z], -1); T = []
    for i in range(k):
        for j in range(6):
            for q in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))): U = np.array([(t[i + a], z[j + b]) for a, b in q]); U = np.concatenate([U, (U + np.roll(U, -1, 0)) / 2]); T.append(pt(U[:, 0], U[:, 1]))
    P = np.array(T); share, Q = cut({"box": {"z": [7, 16]}}, P); F, a = supports.part_forces(P, Q, supports.size); assert abs(a / (2 * np.pi * R * 9) - 1) < 2e-3 and np.abs((F * P).sum((0, 1)) / a - [0, 0, 11.5]).max() < 0.02


def test_a_thin_box_around_a_flat_face_is_not_cut_into_pieces():
    P = mesh(2); spec = {"box": {"z": [9.95, 10.05]}}; share, (at, _, _) = cut(spec, P); assert (share == 1).all() and len(at) == 3 * len(P)
    assert not cut({"not": spec}, P)[0].any()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
