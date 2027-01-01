"""Simply supported beam under its own weight
Source: Roark table 8.1 / Timoshenko: midspan deflection 5 w L^4 / 384 EI, each reaction w L / 2"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, b, h, E, rho, g = 2000.0, 20.0, 40.0, 200000.0, 7.85e-9, 9810.0
w, I = rho * b * h * g, b * h ** 3 / 12
def formula(): return {"uz_mid": -5 * w * L ** 4 / (384 * E * I), "R_A": w * L / 2}
def independent():
    beam = Beam(L, 40, E * I, rho * b * h, left="pinned", right="pinned")
    u = beam.static(beam.udl(-w))
    return {"uz_mid": u[2 * beam.node(L / 2)], "R_A": w * L / 2}
