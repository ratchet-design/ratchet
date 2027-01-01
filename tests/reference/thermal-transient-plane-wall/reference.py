"""Hot wall quenched on both faces (Bi = 1)
Source: Carslaw & Jaeger, plane wall with convection: series solution"""
import numpy as np
from numerics import *  # noqa: E402,F403

rho, c, k, h, L, T0, Ta = 7800.0, 500.0, 20.0, 400.0, 0.05, 500.0, 20.0
t = 0.5 * L * L * rho * c / k
def formula(): return {n: Ta + (T0 - Ta) * wall_series(h * L / k, 0.5, x) for n, x in (("T_mid", 0.0), ("T_face", 1.0))}
def independent():
    T = Heat1D(-L, L, 100, k, rho, c, ("h", h, Ta), ("h", h, Ta)).transient(T0, t, 500)
    return {"T_mid": T[50], "T_face": T[-1]}
