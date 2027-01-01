"""Beam bent past yield and back (kinematic)
Source: bilinear moment-curvature with Masing's rule for the reversal (Masing 1926; Simo and Hughes ch. 1)"""
import numpy as np
from numerics import *  # noqa: E402,F403

E, H, sy, b, h, L = 200000.0, 5000.0, 250.0, 10.0, 10.0, 50.0
ky = 2 * sy / (E * h)
r = H / (E + H)
def curve(m):
    """kappa / ky for M / My = m on the first loading."""
    return brentq(lambda x: (1 - r) / 2 * (3 - 1 / x ** 2) + r * x - m, 1.0, 50.0) if m > 1 else m
def formula():
    k1 = curve(1.3)
    k2 = k1 - 2 * curve((1.3 + 0.9) / 2)
    return {"uz1": -k1 * ky * L * L / 2, "uz2": -k2 * ky * L * L / 2}
def independent():
    f = FibreBeam(b, h, E, sy, H)
    My = sy * b * h * h / 6
    k1, k2 = f.to_moment(1.3 * My, 0.01), f.to_moment(-0.9 * My, 0.01)
    return {"uz1": -k1 * L * L / 2, "uz2": -k2 * L * L / 2}
