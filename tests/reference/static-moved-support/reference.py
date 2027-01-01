"""Clamped beam whose far end is moved
Source: support settlement of a clamped beam: F = 12 E I d / L^3 with Timoshenko shear, M = F L / 2; E A s / L for the stretch"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, h, d, s, E, nu = 200.0, 10.0, 0.5, 0.05, 200000.0, 0.3
I, A, G = h ** 4 / 12, h * h, E / (2 * (1 + nu)); GA = 10 * (1 + nu) / (12 + 11 * nu) * G * A
def out(F): return {"settle_N": F, "settle_Nmm": F * L / 2, "stretch_N": E * A * s / L, "root_N": E * A * s / L}
def formula(): return out(12 * E * I * d / (L ** 3 * (1 + 12 * E * I / (GA * L * L))))
def independent():
    B = Beam(L, 40, E * I, 1.0, GA=GA); i = [k for k in B.free if k < 80]; u = np.zeros(82); u[80] = -d
    u[i] = np.linalg.solve(B.K[np.ix_(i, i)], -(B.K @ u)[i]); return out(-(B.K @ u)[80])
