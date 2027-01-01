"""Bar cycled between +300 and -300 MPa (kinematic)
Source: bilinear rate-independent plasticity (Simo and Hughes, Computational Inelasticity, ch. 1)"""
import numpy as np
from numerics import *  # noqa: E402,F403

E, H, sy = 200000.0, 5000.0, 250.0
sigmas = [300, -300, 300]
def formula():
    p = (300 - sy) / H; eps = [300 / E + p, -300 / E - p, 300 / E + p]
    return {f"ux{i + 1}": 100 * v for i, v in enumerate(eps)}
def independent():
    eps = bar_stress_history(sigmas, E, sy, H)
    return {f"ux{i + 1}": 100 * v for i, v in enumerate(eps)}
