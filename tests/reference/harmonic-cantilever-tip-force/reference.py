"""Cantilever shaken at the tip
Source: Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes)"""
import numpy as np
from numerics import *  # noqa: E402,F403
from cantilever import *  # noqa: E402,F403

F, z = 1.0, 0.02
def formula():
    f = np.linspace(95, 110, 3001)[:, None]
    H = F * PF / (WN ** 2 - (2 * np.pi * f) ** 2 + 2j * z * WN * 2 * np.pi * f)
    return {"uz_peak": float(np.abs(H.sum(axis=1)).max())}
def independent():
    B = fe()
    Fv = B.point(L, F)
    return {"uz_peak": max(abs(B.frf(f, Fv, z)[-2]) for f in np.linspace(99, 105, 601))}
