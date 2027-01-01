"""Sudden force on one mass with damping
Source: u(peak) = F/k (1 + exp(-n pi z / sqrt(1-z^2)))"""
import numpy as np
from numerics import *  # noqa: E402,F403

k, m = 1000 * 100 / 100.0, 1e-5 * 1000
wn = np.sqrt(k / m)

F, z = 100.0, 0.05
wd = wn * np.sqrt(1 - z * z)
def formula():
    d = z * np.pi / np.sqrt(1 - z * z)
    return {"u_peak1": F / k * (1 + np.exp(-d)), "u_peak2": F / k * (1 + np.exp(-3 * d))}
def independent():
    from scipy.integrate import solve_ivp
    s = solve_ivp(lambda t, y: [y[1], (F - 2 * z * wn * m * y[1] - k * y[0]) / m], (0, 0.03), [0, 0], t_eval=[0.009947, 0.029841], rtol=1e-10, atol=1e-12)
    return {"u_peak1": s.y[0][0], "u_peak2": s.y[0][1]}
