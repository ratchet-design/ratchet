"""Bar with a temperature gradient held between walls
Source: Hooke's law with E(T) and thermal strain (Boley and Weiner, Theory of Thermal Stresses)"""
import numpy as np
from numerics import *  # noqa: E402,F403

def formula(): return {"sxx": -(1.2e-5 * 2 * 100 ** 2 / 2) / (np.log(2) / 1000)}
def independent():
    n = 400
    h = 100.0 / n
    x = (np.arange(n) + 0.5) * h
    E = np.interp(20 + 2 * x, [20, 220], [200000, 100000])
    return {"sxx": float(-np.sum(1.2e-5 * 2 * x * h) / np.sum(h / E))}
