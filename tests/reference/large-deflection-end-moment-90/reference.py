"""Cantilever rolled by an end moment to 90 degrees
Source: a constant moment gives a circle of radius E I / M (Bisshopp and Drucker 1945; NAFEMS 3D beam benchmarks)"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, theta = 100.0, 1.5707963267948966
def formula(): return {"uz_tip": -L * (1 - np.cos(theta)) / theta, "ux_tip": L * np.sin(theta) / theta - L}
def independent():
    x, w = gauss(40, 0.0, L)
    return {"uz_tip": -float(np.sum(w * np.sin(theta * x / L))), "ux_tip": float(np.sum(w * np.cos(theta * x / L))) - L}
