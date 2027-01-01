"""Stress wave in a bar: sudden end force
Source: d'Alembert wave solution: u(L) = 2 F L/(E A) at t = 2 L/c, c = sqrt(E/rho)"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, A, E, rho, F = 1000.0, 100.0, 200000.0, 7.85e-9, 1000.0
c = np.sqrt(E / rho)
def formula(): return {"u_t1": F * L / (E * A), "u_t2": 2 * F * L / (E * A)}
def independent():
    n = 400
    h = L / n
    m = np.full(n + 1, rho * A * h)
    m[-1] /= 2
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    P = np.zeros(n + 1)
    P[-1] = F
    steps = 2 * n
    dt = L / c / n
    def acc(u):
        N = E * A * np.diff(u) / h
        r = np.zeros(n + 1)
        r[:-1] += N
        r[1:] -= N
        a = (r + P) / m
        a[0] = 0.0
        return a
    a, out = acc(u), {}
    for i in range(1, steps + 1):
        v += dt / 2 * a
        u += dt * v
        a = acc(u)
        v += dt / 2 * a
        if i == n: out["u_t1"] = float(u[-1])
        if i == 2 * n: out["u_t2"] = float(u[-1])
    return out
