"""Small aluminum cube cooling in air
Source: Lumped capacity, Bi = 0.0025: tau = rho c V / (h A) = 40.5 s"""
import numpy as np
from numerics import *  # noqa: E402,F403

rho, c, k, h, s, T0, Ta = 2700.0, 900.0, 200.0, 100.0, 0.005, 200.0, 20.0
tau = rho * c * s / (3 * h)
def formula(): return {"T_tau": Ta + (T0 - Ta) * np.exp(-1.0), "T_2tau": Ta + (T0 - Ta) * np.exp(-2.0)}
def independent():
    f = lambda t: Ta + (T0 - Ta) * wall_series(h * s / k, k / (rho * c) * t / s ** 2) ** 3
    return {"T_tau": f(tau), "T_2tau": f(2 * tau)}
