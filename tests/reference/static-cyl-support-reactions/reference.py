"""Ring held on its bore in a cylindrical system
Source: statics; Lame: u(b) = 2 p a^2 b / (E (b^2 - a^2)) for a free ring under internal pressure"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, b, p, E, nu = 20.0, 40.0, 10.0, 200000.0, 0.3
def formula(): return {"push_x": 1000.0, "turn_z": 50000.0, "umag_out": 2 * p * a * a * b / (E * (b * b - a * a))}
def independent():  # rings of linear elements, plane stress
    n = 400; r = np.linspace(a, b, n + 1); K, D = np.zeros((n + 1, n + 1)), E / (1 - nu * nu) * np.array([[1, nu], [nu, 1]])
    for e in range(n): h = r[e + 1] - r[e]; m = (r[e] + r[e + 1]) / 2; B = np.array([[-1 / h, 1 / h], [0.5 / m, 0.5 / m]]); K[e:e + 2, e:e + 2] += B.T @ D @ B * m * h
    F = np.zeros(n + 1); F[0] = p * a; return {"push_x": 1000.0, "turn_z": 50000.0, "umag_out": np.linalg.solve(K, F)[-1]}
