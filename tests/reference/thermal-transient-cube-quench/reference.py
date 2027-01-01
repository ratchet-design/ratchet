"""Cube quenched on all faces (3D, Bi = 1)
Source: Product solution: theta_cube = theta_wall(x) theta_wall(y) theta_wall(z)"""
import numpy as np
from numerics import *  # noqa: E402,F403

rho, c, k, h, L, T0, Ta = 7800.0, 480.0, 50.0, 1000.0, 0.05, 800.0, 20.0
al = k / (rho * c)
t = 0.5 * L * L / al
def formula(): return {n: Ta + (T0 - Ta) * wall_series(h * L / k, 0.5, x) ** 3 for n, x in (("T_centre", 0.0), ("T_corner", 1.0))}
def independent():
    n = 20
    d = L / n
    T = np.full((n,) * 3, T0 - Ta)
    steps = int(t / (0.1 * d * d / al)) + 1
    dt = t / steps
    for _ in range(steps):
        dT = np.zeros_like(T)
        for ax in range(3):
            U = np.moveaxis(T, ax, 0)
            R = np.moveaxis(dT, ax, 0)
            flux = al * (U[1:] - U[:-1]) / d
            R[:-1] += flux / d
            R[1:] -= flux / d
            R[-1] -= U[-1] / (rho * c * (d / (2 * k) + 1 / h)) / d
        T += dt * dT
    face = 1 / (1 + h * d / (2 * k))
    return {"T_centre": Ta + T[0, 0, 0], "T_corner": Ta + T[-1, -1, -1] * face ** 3}
