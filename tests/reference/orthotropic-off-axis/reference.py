"""Ply pulled at 30 degrees to its fibres
Source: Lekhnitskii, Theory of Elasticity of an Anisotropic Body; Jones, Mechanics of Composite Materials, ch. 2"""
import numpy as np
from numerics import *  # noqa: E402,F403

E1, E2, n12, G12, s, th = 135000.0, 10000.0, 0.3, 5000.0, 100.0, np.pi / 6
def formula():
    c, n = np.cos(th), np.sin(th)
    ex = c ** 4 / E1 + n ** 4 / E2 + (1 / G12 - 2 * n12 / E1) * n * n * c * c
    gxy = 2 * c ** 3 * n / E1 - 2 * c * n ** 3 / E2 + (c * n ** 3 - c ** 3 * n) * (1 / G12 - 2 * n12 / E1)
    return {"ux_axial": s * ex * 10, "ux_shear": s * gxy * 10}
def independent():
    S = np.zeros((3, 3))
    S[0, 0], S[1, 1], S[0, 1], S[1, 0], S[2, 2] = 1 / E1, 1 / E2, -n12 / E1, -n12 / E1, 1 / G12
    c, n = np.cos(th), np.sin(th)
    T = np.array([[c * c, n * n, 2 * c * n], [n * n, c * c, -2 * c * n], [-c * n, c * n, c * c - n * n]])  # stress into material axes
    sm = T @ np.array([s, 0.0, 0.0])
    e = S @ sm
    Te = np.linalg.inv(T).T
    eg = np.linalg.solve(Te, e)
    return {"ux_axial": float(eg[0]) * 10, "ux_shear": float(eg[2]) * 10}
