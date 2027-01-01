"""Pinned column already carrying a dead load
Source: lambda = (Pcr - P0) / P"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, b, h, E, P0 = 200.0, 10.0, 5.0, 200000.0, 2000.0
EI = E * b * h ** 3 / 12
def formula(): return {"bf1": (np.pi ** 2 * EI / (L * L) - P0) / 1000}
def independent(): return {"bf1": Beam(L, 40, EI, 1.0, tension=-P0, left="pinned", right="pinned").buckling(1000.0)[0]}
