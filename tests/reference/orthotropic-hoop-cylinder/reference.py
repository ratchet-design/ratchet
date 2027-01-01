"""Hoop-wound thick cylinder under pressure
Source: Lekhnitskii's cylindrically anisotropic tube: u = C1 r^k + C2 r^-k, k = sqrt(C_tt / C_rr)"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, b, p = 20.0, 30.0, 50.0
E = [10000.0, 135000.0, 10000.0]
n12, n13, n23 = 0.0222222222, 0.45, 0.3
S = np.array([[1 / E[0], -n12 / E[0], -n13 / E[0]], [-n12 / E[0], 1 / E[1], -n23 / E[1]], [-n13 / E[0], -n23 / E[1], 1 / E[2]]])
C = np.linalg.inv(S)
crr, ctt, crt = C[0, 0], C[1, 1], C[0, 1]
def formula():
    k = np.sqrt(ctt / crr)
    row = lambda r: [(crr * k + crt) * r ** (k - 1), (-crr * k + crt) * r ** (-k - 1)]
    c1, c2 = np.linalg.solve([row(a), row(b)], [-p, 0.0])
    u = lambda r: float(c1 * r ** k + c2 * r ** -k)
    return {"ur_inner": u(a), "ur_outer": u(b)}
def independent():
    n = 200
    x = np.linspace(a, b, 2 * n + 1)
    K, F = np.zeros((2 * n + 1,) * 2), np.zeros(2 * n + 1)
    D = np.array([[crr, crt], [crt, ctt]])
    g, gw = gauss(3)
    for e in range(n):
        i = slice(2 * e, 2 * e + 3)
        for s, w in zip(g, gw):
            N = np.array([s * (s - 1) / 2, 1 - s * s, s * (s + 1) / 2]); dN = np.array([s - 0.5, -2 * s, s + 0.5])
            r, J = N @ x[i], dN @ x[i]
            B = np.array([dN / J, N / r])
            K[i, i] += B.T @ D @ B * w * J * r
    F[0] = p * a
    u = np.linalg.solve(K, F)
    return {"ur_inner": float(u[0]), "ur_outer": float(u[-1])}
