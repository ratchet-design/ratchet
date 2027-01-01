"""Cantilever on a shaker table (sine)
Source: Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes)"""
import numpy as np
from numerics import *  # noqa: E402,F403
from cantilever import *  # noqa: E402,F403

z, g0 = 0.02, 9806.65
def formula():
    f = np.linspace(95, 110, 3001)
    W = 2 * np.pi * f[:, None]
    u = (-g0 * GP / (WN ** 2 - W ** 2 + 2j * z * WN * W)).sum(axis=1)
    a = g0 - (2 * np.pi * f) ** 2 * u
    return {"uz_peak": float(np.abs(u).max()), "az_peak": float(np.abs(a).max() / g0)}
def independent():
    B = fe()
    Fv = B.base_load() * g0
    f = np.linspace(99, 105, 601)
    u = np.array([B.frf(x, Fv, z)[-2] for x in f])
    return {"uz_peak": float(np.abs(u).max()), "az_peak": float(np.abs(g0 - (2 * np.pi * f) ** 2 * u).max() / g0)}
