"""Sudden tip load on a cantilever
Source: Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes)"""
import numpy as np
from numerics import *  # noqa: E402,F403
from cantilever import *  # noqa: E402,F403

F, TQ, TH = 1.0, 0.002453, 0.004906
def formula(): return {n: float(np.sum(F * PF / WN ** 2 * (1 - np.cos(WN * t)))) for n, t in (("uz_quarter", TQ), ("uz_half", TH))}
def independent():
    B = fe(40)
    K, M = B._sub(B.K), B._sub(B.M)
    P = B.point(L, F)[B.free]
    dt = TQ / 2000
    A = np.linalg.inv(M + dt * dt / 4 * K)
    u, v = np.zeros(len(P)), np.zeros(len(P))
    a = np.linalg.solve(M, P)
    out = {}
    for i in range(1, 4001):
        up = u + dt * v + dt * dt / 4 * a
        a1 = A @ (P - K @ up)
        u, v, a = up + dt * dt / 4 * a1, v + dt / 2 * (a + a1), a1
        if i == 2000: out["uz_quarter"] = float(u[-2])
        if i == 4000: out["uz_half"] = float(u[-2])
    return out
