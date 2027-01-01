"""Clamped square plate under pressure, shell elements
Source: Timoshenko & Woinowsky-Krieger, Theory of Plates and Shells, art. 44, table 35: w = 0.00126 p a^4/D, edge moment 0.0513 p a^2"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, h, E, nu, rho, p = 200.0, 2.0, 200000.0, 0.3, 7.85e-9, 0.01
D = E * h ** 3 / (12 * (1 - nu * nu))

def formula(): return {"w_centre": 0.00126532 * p * a ** 4 / D, "s_edge": 6 * 0.051334 * p * a * a / h ** 2}
def independent():
    K, _, _, at, load = plate_ritz(a, a, D, D, nu * D, (1 - nu) / 2 * D, rho * h, "CCCC")
    c = np.linalg.solve(K, load(p))
    d = a / 2000
    wxx = (8 * at(c, d, a / 2) - at(c, 2 * d, a / 2)) / (2 * d * d)
    return {"w_centre": at(c, a / 2, a / 2), "s_edge": 6 * D * abs(wxx) / h ** 2}
