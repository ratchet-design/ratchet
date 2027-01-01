"""NAFEMS FV12: free thin square plate
Source: NAFEMS R0015 test FV12, values as printed on the Altair OptiStruct verification page https://help.altair.com/hwsolvers/os/topics/solvers/os/free_thin_square_plate_fv12_r.htm"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, h, E, nu, rho = 10000.0, 50.0, 200000.0, 0.3, 8e-9
def formula(): return {"f7": 1.622, "f8": 2.360, "f9": 2.922}
def independent():
    D = E * h ** 3 / (12 * (1 - nu * nu))
    K, M, _, _, _ = plate_ritz(a, a, D, D, nu * D, (1 - nu) / 2 * D, rho * h, "FFFF")
    w = np.sqrt(np.abs(sym_modes(K, M)[0])) / (2 * np.pi)
    return {"f7": w[3], "f8": w[4], "f9": w[5]}
