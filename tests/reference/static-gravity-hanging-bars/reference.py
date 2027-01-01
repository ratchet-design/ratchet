"""Two bars hanging under their own weight
Source: sigma(z) = weight below / A, u = integral of sigma / E (bar under its own weight, Timoshenko, Strength of Materials)"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, A, g, r1, r2, E1, E2 = 200.0, 100.0, 9810.0, 7.85e-9, 2.7e-9, 200000.0, 70000.0
def formula(): return {"szz_300": g * (r2 * L + r1 * 100), "uz_end": -g * (r2 * L * L / (2 * E2) + r2 * L * L / E1 + r1 * L * L / (2 * E1)), "weight": g * A * L * (r1 + r2)}
def independent():  # a chain of 400 springs and masses
    n = 200; h = L / n; k = np.r_[np.full(n, E1 * A / h), np.full(n, E2 * A / h)]; m = np.r_[np.full(n, r1 * A * h), np.full(n, r2 * A * h)]
    K, F = np.zeros((2 * n + 1, 2 * n + 1)), np.zeros(2 * n + 1)
    for e in range(2 * n): K[e:e + 2, e:e + 2] += k[e] * np.array([[1, -1], [-1, 1]]); F[e:e + 2] -= m[e] * g / 2
    u = np.zeros(2 * n + 1); u[1:] = np.linalg.solve(K[1:, 1:], F[1:]); i = n // 2
    return {"szz_300": E1 * (u[i - 1] - u[i + 1]) / (2 * h), "uz_end": u[-1], "weight": -F.sum()}
