"""Unsupported beam (free-free)
Source: Blevins table 8-1 (beta L = 4.73004, 7.85320)"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, b, h, E, nu, rho = 200.0, 10.0, 5.0, 200000.0, 0.3, 7.85e-9
A, G = b * h, E / (2 * (1 + nu))
Iz, Iy = b * h ** 3 / 12, h * b ** 3 / 12   # bending in z (flat way) and in y
kap = 10 * (1 + nu) / (12 + 11 * nu)
def f(bl, I): return (bl / L) ** 2 * np.sqrt(E * I / (rho * A)) / (2 * np.pi)
def fe(I, left, right): return Beam(L, 60, E * I, rho * A, GA=kap * G * A, left=left, right=right).freqs(8)

def formula(): return {"f7": f(4.730041, Iz), "f8": f(4.730041, Iy), "f9": f(7.853205, Iz)}
def independent():
    z, y = fe(Iz, "free", "free"), fe(Iy, "free", "free")
    return {"f7": z[2], "f8": y[2], "f9": z[3]}
