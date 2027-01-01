"""Clamped beam that stiffens in tension
Source: von Karman beam: E I w'''' - T w'' = q with T = E A / (2 L) times the integral of w'^2 (Timoshenko, Theory of Plates and Shells, sec. 2)"""
import numpy as np
from numerics import *  # noqa: E402,F403

from scipy.optimize import minimize
L, b, h, E, p = 100.0, 4.0, 2.0, 200000.0, 4.096
EI, EA, q = E * b * h ** 3 / 12, E * b * h, p * b
def formula():
    def beam(T):
        bm = Beam(L, 100, EI, 1.0, tension=T, left="fixed", right="fixed")
        u = bm.static(bm.udl(-q))
        x = np.linspace(0, L, 101)
        return u, float(EA / (2 * L) * np.trapezoid(u[1::2] ** 2, x))
    T = brentq(lambda T_: beam(T_)[1] - T_, 0.0, 1e6)
    return {"uz_mid": float(beam(T)[0][100])}
def independent():
    x, w = gauss(80, 0.0, L)
    n = np.arange(1, 16)[:, None]
    k = 2 * np.pi * n / L
    f, d1, d2 = (1 - np.cos(k * x)) / 2, k * np.sin(k * x) / 2, k * k * np.cos(k * x) / 2
    def energy(a):
        s1, s2 = a @ d1, a @ d2
        S1 = np.sum(w * s1 ** 2)
        U = 0.5 * EI * np.sum(w * s2 ** 2) + EA / (8 * L) * S1 ** 2 - q * np.sum(w * (a @ f))
        g = EI * d2 @ (w * s2) + EA / (2 * L) * S1 * (d1 @ (w * s1)) - q * f @ w
        return U, g
    a = minimize(energy, np.r_[3.0, np.zeros(len(n) - 1)], jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 2000}).x
    mid = (1 - np.cos(np.pi * n[:, 0])) / 2
    return {"uz_mid": -float(a @ mid)}
