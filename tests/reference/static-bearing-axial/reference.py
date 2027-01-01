"""Pin load along a strip through a hole
Source: Uniform tension F/A far from the hole (St Venant)"""
import numpy as np
from numerics import *  # noqa: E402,F403

F, A, E = 4000.0, 40.0 * 5.0, 200000.0
def formula(): return {"sxx_far": F / A, "ux_100": F * 100 / (A * E)}
def independent():
    n = 170
    K = np.zeros((n + 1, n + 1))
    for e in range(n): K[e:e + 2, e:e + 2] += E * A * np.array([[1, -1], [-1, 1]])
    f = np.zeros(n + 1)
    f[-1] = F
    u = np.r_[0, np.linalg.solve(K[1:, 1:], f[1:])]
    return {"sxx_far": E * (u[81] - u[79]) / 2, "ux_100": u[100]}
