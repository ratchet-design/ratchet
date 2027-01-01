"""Portal frame with fixed feet under a side load
Source: Slope-deflection, Kleinlogel Rigid Frame Formulas: sway = H h^3/(12 EI) (3k+2)/(6k+1), base moment H h (3k+1)/(2 (6k+1))"""
import numpy as np
from numerics import *  # noqa: E402,F403

h, L, H, E, D, d = 500.0, 500.0, 500.0, 200000.0, 30.0, 26.0
I, A = np.pi * (D ** 4 - d ** 4) / 64, np.pi * (D ** 2 - d ** 2) / 4
def formula():
    k = h / L
    return {"ux_B": H * h ** 3 / (12 * E * I) * (3 * k + 2) / (6 * k + 1), "M_A": -H * h * (3 * k + 1) / (2 * (6 * k + 1))}
def independent():
    X = np.array([[0, 0], [0, h], [L, h], [L, 0]], float)   # plane x-z, dofs (ux, uz, ry) with ry = -dw/dx
    K = np.zeros((12, 12))
    for i, j in ((0, 1), (1, 2), (3, 2)):
        l = np.linalg.norm(X[j] - X[i])
        c, s = (X[j] - X[i]) / l
        k = np.zeros((6, 6))
        k[np.ix_([0, 3], [0, 3])] = E * A / l * np.array([[1, -1], [-1, 1]])
        k[np.ix_([1, 2, 4, 5], [1, 2, 4, 5])] = E * I / l ** 3 * np.array([[12, 6 * l, -12, 6 * l], [6 * l, 4 * l * l, -6 * l, 2 * l * l],
                                                                        [-12, -6 * l, 12, -6 * l], [6 * l, 2 * l * l, -6 * l, 4 * l * l]])
        T = np.zeros((6, 6))
        T[:3, :3] = T[3:, 3:] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
        dofs = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
        K[np.ix_(dofs, dofs)] += T.T @ k @ T
    F, u = np.zeros(12), np.zeros(12)
    F[3] = H
    free = list(range(3, 9))
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    R = K @ u - F
    return {"ux_B": u[3], "M_A": -R[2]}   # this plane's rotation is opposite to the global ry
