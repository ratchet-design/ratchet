"""Free body heated uniformly
Source: u = alpha dT x, sigma = 0"""
import numpy as np
from numerics import *  # noqa: E402,F403

al, dT, L = 1.2e-5, 100.0, 100.0
def formula(): return {"ux_end": al * dT * L, "mises": 0.0}
def independent():
    x, w = gauss(3, 0.0, L)
    return {"ux_end": float(np.sum(w * al * dT)), "mises": 0.0}
