"""Sphere pressed on a flat (Hertz)
Source: Hertz, J. reine angew. Math. 92 (1882); Johnson, Contact Mechanics, sec. 4.2 and table 4.1"""
import numpy as np
from numerics import *  # noqa: E402,F403

R, E, nu = 10.0, 200000.0, 0.3
Es = E / (2 * (1 - nu * nu))

F = 1000.0
a = (3 * F * R / (4 * Es)) ** (1 / 3)
p0 = 3 * F / (2 * np.pi * a * a)
def axis(z):
    """sigma_z and von Mises on the axis under a Hertz point load (Huber), z in units of a."""
    A = 1 - z * np.arctan(1 / z)
    sr = -p0 * ((1 + nu) * A - 0.5 / (1 + z * z))
    sz = -p0 / (1 + z * z)
    return -sz, abs(sr - sz)
def face(n):
    x, w = gauss(n, 0.02, 0.15)
    X, Y = np.meshgrid(x, x)
    return float(np.sum(np.outer(w, w) * p0 * np.sqrt(1 - (X * X + Y * Y) / a ** 2)) / w.sum() ** 2)
def formula(): return {"p_face": face(20), "sz_depth": p0 / 2, "mises_depth": 0.620 * p0}
def independent():
    x, w = gauss(60, 0.0, np.pi / 2)
    total = 2 * np.pi * a * a * float(np.sum(w * np.cos(x) * np.sin(x) * np.cos(x)))
    peak = F / total
    t = np.linspace(0.02, 0.15, 400)
    X, Y = np.meshgrid(t, t)
    return {"p_face": float(np.mean(peak * np.sqrt(1 - (X * X + Y * Y) / a ** 2))), "sz_depth": axis(1.0)[0],
            "mises_depth": float(max(axis(z)[1] for z in np.linspace(0.05, 2, 4000)))}
