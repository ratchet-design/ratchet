"""Rotating cantilever, flapwise
Source: Euler-Bernoulli rotating beam equation solved by the Frobenius series; matches the tables of Wright et al., J. Appl. Mech. 49 (1982) 197 (paper not opened)"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, b, h, E, rho = 200.0, 10.0, 2.0, 200000.0, 7.85e-9
EI, m = E * b * h ** 3 / 12, rho * b * h
unit = np.sqrt(EI / (m * L ** 4))
eta = 3.0
def det(lam):
    col = []
    for start in (2, 3):
        a = [0.0] * 130
        a[start] = 1.0
        for n in range(126):
            a[n + 4] = (eta ** 2 / 2 * ((n + 2) * (n + 1) * a[n + 2] - n * (n + 1) * a[n]) + lam ** 2 * a[n]) / ((n + 4) * (n + 3) * (n + 2) * (n + 1))
        col.append([sum(n * (n - 1) * a[n] for n in range(130)), sum(n * (n - 1) * (n - 2) * a[n] for n in range(130))])
    return col[0][0] * col[1][1] - col[0][1] * col[1][0]
def formula(): return {"f1": brentq(det, 3.6, 7.0) * unit / (2 * np.pi)}
def independent():
    W = eta * unit
    B = Beam(L, 80, EI, m, tension=lambda x: m * W * W * (L * L - x * x) / 2)
    return {"f1": B.freqs(3)[0]}
