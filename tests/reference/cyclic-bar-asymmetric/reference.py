"""Bar pulled to 300 and pushed to -210 MPa (kinematic)
Source: bilinear rate-independent plasticity (Simo and Hughes, Computational Inelasticity, ch. 1)"""
import numpy as np
from numerics import *  # noqa: E402,F403

E, H, sy = 200000.0, 5000.0, 250.0
sigmas = [300, -210, 0]
def formula():
    p1 = (300 - sy) / H; p2 = (-210 + sy) / H; eps = [300 / E + p1, -210 / E + p2, p2]
    return {f"ux{i + 1}": 100 * v for i, v in enumerate(eps)}
def independent():
    eps = bar_stress_history(sigmas, E, sy, H)
    return {f"ux{i + 1}": 100 * v for i, v in enumerate(eps)}
