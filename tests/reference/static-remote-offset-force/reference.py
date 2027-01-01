"""Shaft loaded by a force on an offset arm (bending and torsion)
Source: Bending PL^3/3EI + shear (kappa=6(1+nu)/(7+6nu)); torsion tau = T r/J"""
import numpy as np
from numerics import *  # noqa: E402,F403

F, e, L, d, E, nu = 500.0, 100.0, 150.0, 20.0, 200000.0, 0.3
I, J, A, G = np.pi * d ** 4 / 64, np.pi * d ** 4 / 32, np.pi * d ** 2 / 4, E / (2 * (1 + nu))
kap = 6 * (1 + nu) / (7 + 6 * nu)
T = F * e
def formula():
    return {"uz_axis": -(F * L ** 3 / (3 * E * I) + F * L / (kap * G * A)), "uy_twist": T * L / (G * J) * d / 2,
            "sxx_top": F * (L - 75) * (d / 2) / I, "sxy_top": T * (d / 2) / J}
def independent():
    B = Beam(L, 30, E * I, 1.0, GA=kap * G * A)
    u = B.static(B.point(L, -F))
    n = 30
    K = np.zeros((n + 1, n + 1))
    for i in range(n): K[i:i + 2, i:i + 2] += G * J / (L / n) * np.array([[1, -1], [-1, 1]])
    m = np.zeros(n + 1)
    m[-1] = T
    th = np.r_[0, np.linalg.solve(K[1:, 1:], m[1:])]
    return {"uz_axis": u[-2], "uy_twist": th[-1] * d / 2, "sxx_top": abs(B.moment(u, 75.0)) * d / 2 / I, "sxy_top": G * (d / 2) * (th[-1] - th[0]) / L}
