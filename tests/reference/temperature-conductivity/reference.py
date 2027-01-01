"""Wall whose conductivity rises with temperature
Source: Kirchhoff's transformation (Carslaw and Jaeger, Conduction of Heat in Solids, sec. 1.6)"""
import numpy as np
from numerics import *  # noqa: E402,F403

k0, k1, L, T1 = 20.0, 60.0, 0.1, 200.0
beta = (k1 - k0) / T1
def phi(T): return k0 * T + beta * T * T / 2
def formula(): return {"T_mid": (-k0 + np.sqrt(k0 * k0 + 2 * beta * phi(T1) / 2)) / beta, "qx": -phi(T1) / L}
def independent():
    n = 100
    T = np.linspace(0, T1, n + 1) ** 1.0
    for _ in range(100):
        k = k0 + beta * (T[:-1] + T[1:]) / 2
        K = np.zeros((n + 1, n + 1))
        for e in range(n): K[e:e + 2, e:e + 2] += k[e] * n / L * np.array([[1, -1], [-1, 1]])
        T[1:-1] = np.linalg.solve(K[1:-1, 1:-1], -K[1:-1, -1] * T1)
    return {"T_mid": float(T[n // 2]), "qx": float(-(k0 + beta * (T[0] + T[1]) / 2) * (T[1] - T[0]) * n / L)}
