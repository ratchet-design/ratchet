"""Natural frequencies of a simply supported square plate, shell elements
Source: Navier: f_mn = (pi/2)(m^2+n^2)/a^2 sqrt(D/(rho t)); Blevins, Formulas for Natural Frequency and Mode Shape, table 11-4"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, h, E, nu, rho = 200.0, 2.0, 200000.0, 0.3, 7.85e-9
D = E * h ** 3 / (12 * (1 - nu * nu))

def formula():
    f = lambda m, n: np.pi / 2 * (m * m + n * n) / a ** 2 * np.sqrt(D / (rho * h))
    return {"f1": f(1, 1), "f2": f(1, 2), "f4": f(2, 2)}
def independent():
    K, M, _, _, _ = plate_ritz(a, a, D, D, nu * D, (1 - nu) / 2 * D, rho * h, "SSSS")
    f = np.sqrt(np.abs(sym_modes(K, M)[0])) / (2 * np.pi)
    return {"f1": f[0], "f2": f[1], "f4": f[3]}
