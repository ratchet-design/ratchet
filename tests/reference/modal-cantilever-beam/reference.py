"""Cantilever beam, first bending frequencies
Source: Blevins, Formulas for Natural Frequency and Mode Shape, table 8-1"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, b, h, E, nu, rho = 200.0, 10.0, 5.0, 200000.0, 0.3, 7.85e-9
A, G = b * h, E / (2 * (1 + nu))
Iz, Iy = b * h ** 3 / 12, h * b ** 3 / 12   # bending in z (flat way) and in y
kap = 10 * (1 + nu) / (12 + 11 * nu)
def f(bl, I): return (bl / L) ** 2 * np.sqrt(E * I / (rho * A)) / (2 * np.pi)
def fe(I, left, right): return Beam(L, 60, E * I, rho * A, GA=kap * G * A, left=left, right=right).freqs(8)

def formula(): return {"f1": f(1.875104, Iz), "f2": f(1.875104, Iy), "f3": f(4.694091, Iz)}
def independent():
    z, y = fe(Iz, "fixed", "free"), fe(Iy, "fixed", "free")
    return {"f1": z[0], "f2": y[0], "f3": z[1]}
