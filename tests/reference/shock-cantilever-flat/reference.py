"""Cantilever under a flat 10 g spectrum
Source: Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes), srss"""
import numpy as np
from numerics import *  # noqa: E402,F403
from cantilever import *  # noqa: E402,F403

g0, Sa = 9806.65, 10 * 9806.65
def curv(n, x):
    be = BL[n] / L
    return be ** 2 * (np.cosh(be * x) + np.cos(be * x) - SG[n] * (np.sinh(be * x) + np.sin(be * x)))
def formula():
    u = np.sqrt(np.sum((GP * Sa / WN ** 2) ** 2))
    gam = 2 * SG / BL
    k20 = np.array([gam[n] * curv(n, 20.0) * Sa / WN[n] ** 2 for n in range(5)])
    return {"uz_tip": float(u), "sxx_20": float(E * h / 2 * np.sqrt(np.sum(k20 ** 2)))}
def independent():
    B = fe(200)
    om, S = B.modes()
    r = -B.base_load()
    q = [(S[:, n] @ r) * Sa / om[n] ** 2 for n in range(5)]
    u = np.sqrt(sum((q[n] * S[-2, n]) ** 2 for n in range(5)))
    s = np.sqrt(sum((q[n] * B.moment(S[:, n], 20.0) / EI) ** 2 for n in range(5)))
    return {"uz_tip": float(u), "sxx_20": float(E * h / 2 * s)}
