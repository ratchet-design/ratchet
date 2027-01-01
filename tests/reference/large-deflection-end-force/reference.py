"""Cantilever with a large end force (elastica)
Source: Bisshopp and Drucker, Quart. Appl. Math. 3 (1945) 272; Mattiasson (1981) tables: dv/L = 0.714, dh/L = 0.388 at F L^2/EI = 5"""
import numpy as np
from numerics import *  # noqa: E402,F403

from scipy.special import ellipe, ellipeinc, ellipk, ellipkinc
L, alpha = 100.0, 5.0
def formula():
    def parts(p):
        t1 = np.arcsin(1 / (p * np.sqrt(2)))
        return ellipk(p * p) - ellipkinc(t1, p * p), ellipe(p * p) - ellipeinc(t1, p * p)
    p = brentq(lambda q: parts(q)[0] - np.sqrt(alpha), 1 / np.sqrt(2) + 1e-9, 1 - 1e-12)
    dv = 1 - 2 / np.sqrt(alpha) * parts(p)[1]
    xl = np.sqrt(2 * (2 * p * p - 1) / alpha)
    return {"uz_tip": -dv * L, "ux_tip": (xl - 1) * L}
def independent():
    def run(k0, n=2000):
        y = np.array([0.0, k0, 0.0, 0.0])
        f = lambda v: np.array([v[1], -alpha * np.cos(v[0]), np.cos(v[0]), np.sin(v[0])])
        h = 1.0 / n
        for _ in range(n):
            k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y
    k0 = brentq(lambda k: run(k, 400)[1], 1.0, np.sqrt(2 * alpha))
    y = run(k0)
    return {"uz_tip": -float(y[3]) * L, "ux_tip": (float(y[2]) - 1) * L}
