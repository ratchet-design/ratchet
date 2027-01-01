"""Compressed beam at half its buckling load: f1 drops
Source: Blevins table 8-8: f = f0 sqrt(1 + P/(n^2 Pcr)), pinned beam under axial force"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, b, h, E, rho = 200.0, 10.0, 2.0, 200000.0, 7.85e-9
EI, m = E * b * h ** 3 / 12, rho * b * h
Pcr = np.pi ** 2 * EI / L ** 2
def f(n, P): return n * n * np.pi / (2 * L * L) * np.sqrt(EI / m) * np.sqrt(1 + P / (n * n * Pcr))

P = -164.5
def formula(): return {"f1": f(1, P), "f2": f(2, P)}
def independent():
    w = Beam(L, 60, EI, m, tension=P, left="pinned", right="pinned").freqs(4)
    return {"f1": w[0], "f2": w[1]}
