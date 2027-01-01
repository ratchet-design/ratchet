"""Spinning thin disc, two-nodal-diameter mode
Source: Lamb and Southwell (1921): w^2 = w0^2 + (3+nu - ...)W^2, coefficient 2.35 for two nodal diameters at nu=0.3; w0 from the free-plate Bessel equation"""
import numpy as np
from numerics import *  # noqa: E402,F403

from scipy.special import iv, ivp, jv, jvp
R, t, E, nu, rho, W = 150.0, 1.5, 200000.0, 0.3, 7.85e-9, 400.0
D = E * t ** 3 / (12 * (1 - nu * nu))
n = 2
def bc(k):
    rows = []
    for Z, Zp, s in ((jv, jvp, -1.0), (iv, ivp, 1.0)):
        z, d1, d2 = Z(n, k * R), k * Zp(n, k * R), k * k * Zp(n, k * R, 2)
        rows.append([d2 + nu * (d1 / R - n * n * z / R ** 2), s * k * k * d1 - (1 - nu) * n * n / R ** 2 * (d1 - z / R)])
    return rows[0][0] * rows[1][1] - rows[1][0] * rows[0][1]
def formula():
    ks = np.linspace(0.3, 4.0, 2000) / R
    k = next(brentq(bc, x, y) for x, y in zip(ks, ks[1:]) if bc(x) * bc(y) < 0)
    w0 = k * k * np.sqrt(D / (rho * t))
    lam = 2 * 4 * (3 + nu) / 8 - n * n * (1 + 3 * nu) / 8
    return {"f2": np.sqrt(w0 ** 2 + lam * W ** 2) / (2 * np.pi)}
def independent():
    r, gw = gauss(40, 0.0, R)
    pw = range(n, n + 12, 2)
    f = np.array([(r / R) ** p for p in pw])
    f1 = np.array([p / R * (r / R) ** (p - 1) for p in pw])
    f2 = np.array([p * (p - 1) / R ** 2 * (r / R) ** (p - 2) for p in pw])
    lap = f2 + f1 / r - n * n * f / r ** 2
    rr = f2
    tt = f1 / r - n * n * f / r ** 2
    rt = n * (f1 / r - f / r ** 2)
    A = lambda P, Q: (P * (gw * r)) @ Q.T
    K = D * (A(lap, lap) - (1 - nu) * (A(rr, tt) + A(tt, rr)) + 2 * (1 - nu) * A(rt, rt))
    sr = (3 + nu) / 8 * rho * W * W * (R * R - r * r)
    st = rho * W * W / 8 * ((3 + nu) * R * R - (1 + 3 * nu) * r * r)
    K += t * (A(f1 * sr, f1) + n * n * A(f / r * st, f / r))
    return {"f2": float(np.sqrt(sym_modes(K, rho * t * A(f, f))[0][0]) / (2 * np.pi))}
