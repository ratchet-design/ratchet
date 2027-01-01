"""One mass on a spring driven through resonance
Source: u = (F/k) / sqrt((1-r^2)^2 + (2 z r)^2)"""
import numpy as np
from numerics import *  # noqa: E402,F403

k, m = 1000 * 100 / 100.0, 1e-5 * 1000
wn = np.sqrt(k / m)
fn = wn / (2 * np.pi)

F, z = 100.0, 0.02
def formula(): return {"ux_peak": F / k / (2 * z * np.sqrt(1 - z * z)), "f_peak": fn * np.sqrt(1 - 2 * z * z)}
def independent():
    fr = fn * np.sqrt(1 - 2 * z * z)
    return {"ux_peak": steady(fr, F, z, k, m), "f_peak": fr}
