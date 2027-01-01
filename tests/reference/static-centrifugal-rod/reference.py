"""Radial rod spinning about an axis outside it
Source: sigma(x) = rho w^2 (r2^2 - x^2)/2 from equilibrium of the outer part"""
import numpy as np
from numerics import *  # noqa: E402,F403

r1, r2, E, rho, w = 50.0, 250.0, 200000.0, 7.85e-9, 500.0
def formula():
    return {"sxx_100": rho * w * w * (r2 ** 2 - 100.0 ** 2) / 2, "ux_tip": rho * w * w / (2 * E) * (r2 ** 2 * (r2 - r1) - (r2 ** 3 - r1 ** 3) / 3)}
def independent():
    n = 100
    x = np.linspace(r1, r2, n + 1)
    K, F = np.zeros((n + 1, n + 1)), np.zeros(n + 1)
    for e in range(n):
        h = x[e + 1] - x[e]
        K[e:e + 2, e:e + 2] += E / h * np.array([[1, -1], [-1, 1]])
        for g, k in zip(*gauss(3, x[e], x[e + 1])):
            F[e:e + 2] += k * rho * w * w * g * np.array([x[e + 1] - g, g - x[e]]) / h
    u = np.zeros(n + 1)
    u[1:] = np.linalg.solve(K[1:, 1:], F[1:])
    i = int(round((100.0 - r1) / (r2 - r1) * n))
    return {"sxx_100": E * (u[i + 1] - u[i - 1]) / (x[i + 1] - x[i - 1]), "ux_tip": u[-1]}
