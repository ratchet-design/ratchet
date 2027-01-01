"""Bar heated between two walls
Source: sigma = -E alpha dT"""
import numpy as np
from numerics import *  # noqa: E402,F403

E, nu, al, dT, L, w = 200000.0, 0.3, 1.2e-5, 100.0, 100.0, 10.0
def formula(): return {"sxx": -E * al * dT, "uy_width": (al * dT + nu * al * dT) * w}
def independent():
    A = w * w
    n = 10
    K, F = np.zeros((n + 1, n + 1)), np.zeros(n + 1)
    for e in range(n):
        K[e:e + 2, e:e + 2] += E * A / (L / n) * np.array([[1, -1], [-1, 1]])
        F[e:e + 2] += E * A * al * dT * np.array([-1, 1])
    u = np.zeros(n + 1)
    u[1:n] = np.linalg.solve(K[1:n, 1:n], F[1:n])
    s = E * ((u[1] - u[0]) / (L / n) - al * dT)
    return {"sxx": s, "uy_width": (al * dT - nu * s / E) * w}
