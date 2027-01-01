"""Strip pulled out of a friction clamp
Source: shear lag with rigid plastic friction: slip length F/(mu p b), end movement F^2 / (2 mu p b E A)"""
import numpy as np
from numerics import *  # noqa: E402,F403

F, mu, p, b, t, E, L = 1500.0, 0.3, 10.0, 10.0, 2.0, 200000.0, 100.0
q = mu * p * b
def formula(): return {"ux_end": F * F / (2 * q * E * b * t)}
def independent():
    n = 2000
    h, kt = L / n, 3e6
    u = np.zeros(n + 1)
    K = E * b * t / h * (np.diag(np.r_[1.0, 2 * np.ones(n - 1), 1.0]) - np.eye(n + 1, k=1) - np.eye(n + 1, k=-1))
    w = np.r_[0.5, np.ones(n - 1), 0.5] * h
    P = np.zeros(n + 1); P[-1] = F
    slip = np.zeros(n + 1, dtype=bool)
    for _ in range(200):
        J = K + np.diag(np.where(slip, 0.0, kt * w))
        u = np.linalg.solve(J, P - np.where(slip, q * w, 0.0))
        new = kt * u * w > q * w
        if np.array_equal(new, slip): break
        slip = new
    return {"ux_end": float(u[-1])}
