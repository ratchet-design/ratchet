"""NAFEMS T3: bar with a sine temperature at one end
Source: NAFEMS T3, target 36.60 C at x = 80 mm, t = 32 s https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t3.htm"""
import numpy as np
from numerics import *  # noqa: E402,F403

rho, c, k, L = 7200.0, 440.5, 35.0, 0.1
def formula(): return {"T_80": 36.60}
def independent():
    H = Heat1D(0, L, 100, k, rho, c, ("T", 0.0), ("T", lambda t: 100 * np.sin(np.pi * t / 40)))
    return {"T_80": H.transient(0.0, 32.0, 640)[80]}
