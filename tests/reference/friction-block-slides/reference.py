"""Block that slides until a spring catches it
Source: Coulomb's law: u = (T - mu N) / k"""
import numpy as np
from numerics import *  # noqa: E402,F403

T, mu, N, k = 80.0, 0.25, 200.0, 100.0
def formula(): return {"ux_front": (T - mu * N) / k, "shear_N": mu * N}
def independent():
    u, fr, kt = 0.0, 0.0, 1e7
    for load in np.linspace(0, T, 8001)[1:]:
        stick = (load - k * u)
        if stick > mu * N * load / T: u, fr = (load - mu * N * load / T) / k, mu * N * load / T
        else: fr = stick
    return {"ux_front": float(u), "shear_N": float(fr)}
