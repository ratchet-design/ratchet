"""Bar with a temperature gradient pulled
Source: Hooke's law with E(T) and thermal strain (Boley and Weiner, Theory of Thermal Stresses)"""
import numpy as np
from numerics import *  # noqa: E402,F403

def formula(): return {"ux_end": 200 * np.log(2) / 1000 + 1.2e-5 * 2 * 100 ** 2 / 2, "T_mid": 120.0}
def independent():
    x, w = gauss(40, 0.0, 100.0)
    T = 20 + 2 * x
    return {"ux_end": float(np.sum(w * (200 / np.interp(T, [20, 220], [200000, 100000]) + 1.2e-5 * (T - 20)))), "T_mid": 120.0}
