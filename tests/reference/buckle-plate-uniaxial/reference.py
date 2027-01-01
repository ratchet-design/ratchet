"""Simply supported square plate in compression
Source: Timoshenko & Gere, Theory of Elastic Stability: sigma_cr = 4 pi^2 D / (b^2 t)"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, t, E, nu = 100.0, 1.0, 200000.0, 0.3
D = E * t ** 3 / (12 * (1 - nu * nu))
def formula(): return {"bf1": 4 * np.pi ** 2 * D / a ** 2 * a / 1000}
def independent():
    K, M, Kg, _, _ = plate_ritz(a, a, D, D, nu * D, (1 - nu) / 2 * D, 1.0, "SSSS", Nx=1000.0 / a)
    mu = eigh(Kg, K, eigvals_only=True)
    return {"bf1": 1 / mu[-1]}
