"""Cylinder pressed on a flat (Hertz line contact)
Source: Hertz (1882); Johnson, Contact Mechanics, sec. 4.2 (line contact)"""
import numpy as np
from numerics import *  # noqa: E402,F403

R, E, nu = 10.0, 200000.0, 0.3
Es = E / (2 * (1 - nu * nu))

P1 = 200.0
a = np.sqrt(4 * P1 * R / (np.pi * Es))
p0 = 2 * P1 / (np.pi * a)
def axis(z):
    """sigma_z and von Mises on the axis under a Hertz line load, plane strain, z in units of a."""
    r = np.sqrt(1 + z * z)
    sx = -p0 * ((1 + 2 * z * z) / r - 2 * z)
    sz = -p0 / r
    sy = nu * (sx + sz)
    return -sz, np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2))
def formula():
    F = lambda t: 0.5 * (t * np.sqrt(1 - t * t) + np.arcsin(t))   # integral of sqrt(1-t^2)
    t0, t1 = 0.01 / a, 0.09 / a
    return {"p_face": p0 * (F(t1) - F(t0)) / (t1 - t0), "sy_depth": p0 / np.sqrt(2), "mises_depth": 0.558 * p0}
def independent():
    x, w = gauss(60, -np.pi / 2, np.pi / 2)
    peak = P1 / (a * float(np.sum(w * np.cos(x) ** 2)))
    t = np.linspace(0.01, 0.09, 4000)
    return {"p_face": float(np.mean(peak * np.sqrt(1 - (t / a) ** 2))), "sy_depth": axis(1.0)[0],
            "mises_depth": float(max(axis(z)[1] for z in np.linspace(0, 2, 4000)))}
