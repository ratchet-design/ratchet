"""Bimetal strip bends when heated
Source: Timoshenko, Analysis of bi-metal thermostats, J. Opt. Soc. Am. 11 (1925) 233"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, t, E1, E2, a1, a2, dT = 100.0, 1.0, 200000.0, 100000.0, 1.2e-5, 2.3e-5, 20.0
def formula():
    m, n, h = 1.0, E1 / E2, 2 * t
    k = 6 * (a2 - a1) * dT * (1 + m) ** 2 / (h * (3 * (1 + m) ** 2 + (1 + m * n) * (m * m + 1 / (m * n))))
    return {"uz_tip": -k * L * L / 2}
def independent():
    A = np.zeros((2, 2))
    f = np.zeros(2)
    for z0, z1, E, al in ((-t, 0, E1, a1), (0, t, E2, a2)):
        z, w = gauss(3, z0, z1)
        for zi, wi in zip(z, w):
            v = np.array([1.0, zi])
            A += wi * E * np.outer(v, v)
            f += wi * E * al * dT * v
    kappa = np.linalg.solve(A, f)[1]
    return {"uz_tip": -kappa * L * L / 2}
