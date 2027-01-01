"""One mass on a spring below resonance
Source: u = (F/k) / sqrt((1-r^2)^2 + (2 z r)^2)"""
import numpy as np
from numerics import *  # noqa: E402,F403

k, m = 1000 * 100 / 100.0, 1e-5 * 1000
wn = np.sqrt(k / m)
fn = wn / (2 * np.pi)

F, z = 100.0, 0.02
def formula():
    r = 25.0 / fn
    return {"ux_25": F / k / np.sqrt((1 - r * r) ** 2 + (2 * z * r) ** 2)}
def independent(): return {"ux_25": steady(25.0, F, z, k, m)}
