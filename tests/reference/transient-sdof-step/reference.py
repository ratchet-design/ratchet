"""Sudden force on one mass
Source: u(t) = F/k (1 - cos wn t)"""
import numpy as np
from numerics import *  # noqa: E402,F403

k, m = 1000 * 100 / 100.0, 1e-5 * 1000
wn = np.sqrt(k / m)

F, TQ, TH = 100.0, 0.004967, 0.009935
def formula(): return {"u_quarter": F / k * (1 - np.cos(wn * TQ)), "u_half": F / k * (1 - np.cos(wn * TH))}
def independent():
    from scipy.integrate import solve_ivp
    s = solve_ivp(lambda t, y: [y[1], (F - k * y[0]) / m], (0, TH), [0, 0], t_eval=[TQ, TH], rtol=1e-10, atol=1e-12)
    return {"u_quarter": s.y[0][0], "u_half": s.y[0][1]}
