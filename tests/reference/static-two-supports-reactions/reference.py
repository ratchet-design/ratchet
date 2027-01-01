"""Beam on two supports, reactions by hand
Source: statics: F (L - a) / L and F a / L"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, a, F, P, g, r = 200.0, 50.0, 1000.0, 600.0, 9.81e6, 7.85e-9
W1, W2 = r * g * 200 * 100, r * g * 20 * 10 * 3  # beam, pad
def formula(): return {"down_left": F * (L - a) / L, "down_right": F * a / L, "pull_left_x": P, "pull_left_z": P * 5 / L, "pull_right_z": P * 5 / L, "weight_left": W1 / 2 + W2 * (L - a) / L, "weight_right": W1 / 2 + W2 * a / L}
def independent():  # three equations of balance per case: unknowns Ax, Az, Bz; load (Fx, Fz) at (x, z), z from the supports
    s = lambda *f: np.abs(np.linalg.solve(np.array([[1.0, 0, 0], [0, 1, 1], [0, 0, L]]), [-sum(q[0] for q in f), -sum(q[1] for q in f), -sum(q[2] * q[1] - q[3] * q[0] for q in f)]))
    d, p, w = s((0, -F, a, 13)), s((P, 0, L, 5)), s((0, -W1, L / 2, 5), (0, -W2, a, 11.5))
    return {"down_left": d[1], "down_right": d[2], "pull_left_x": p[0], "pull_left_z": p[1], "pull_right_z": p[2], "weight_left": w[1], "weight_right": w[2]}
