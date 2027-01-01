"""Pin fin with convective tip
Source: Incropera, fin with convection at the tip (table 3.4, case A)"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, D, k, h, Tb, Ta = 0.1, 0.01, 200.0, 25.0, 100.0, 20.0
m = np.sqrt(4 * h / (k * D))
def theta(x): return (np.cosh(m * (L - x)) + h / (m * k) * np.sinh(m * (L - x))) / (np.cosh(m * L) + h / (m * k) * np.sinh(m * L))
def formula(): return {"T_tip": Ta + (Tb - Ta) * theta(L), "T_half": Ta + (Tb - Ta) * theta(L / 2)}
def independent():
    H = Heat1D(0, L, 100, k, 1.0, 1.0, ("T", Tb), ("h", h, Ta))
    H.add_surface(h * 4 / D, Ta)
    T = H.steady()
    return {"T_tip": T[-1], "T_half": T[50]}
