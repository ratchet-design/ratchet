"""Thick cylinder, hot inside
Source: Timoshenko & Goodier, Theory of Elasticity, art. 150: thick cylinder with a logarithmic temperature"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, b, E, nu, al, Ti = 20.0, 40.0, 200000.0, 0.3, 1.2e-5, 100.0
lg = np.log(b / a)
def hoop(r): return E * al * Ti / (2 * (1 - nu) * lg) * (1 - np.log(b / r) - a * a / (b * b - a * a) * (1 + b * b / r ** 2) * lg)
def formula(): return {"hoop_in": hoop(a), "hoop_out": hoop(b), "T_mid": 20 + Ti * np.log(b / 30) / lg}
def independent():
    f = radial(a, b, E, nu, "plane_strain", alpha=al, dT=lambda r: Ti * np.log(b / r) / lg)
    T = Heat1D(a / 1000, b / 1000, 100, 50.0, 1.0, 1.0, ("T", 120.0), ("T", 20.0), kind="cylinder").steady()
    return {"hoop_in": f(a)[2], "hoop_out": f(b)[2], "T_mid": T[50]}
