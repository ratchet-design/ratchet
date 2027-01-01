"""Bar loaded past yield and unloaded
Source: bilinear rate-independent plasticity (Simo and Hughes, Computational Inelasticity, ch. 1)"""
import numpy as np
from numerics import *  # noqa: E402,F403

E, H, sy = 200000.0, 5000.0, 250.0
sigmas = [300, 0]
def formula():
    eps = [sigmas[0] / E + (sigmas[0] - sy) / H, (sigmas[0] - sy) / H]
    return {**{f"ux{i + 1}": 100 * v for i, v in enumerate(eps)}, "peeq": (sigmas[0] - sy) / H}
def independent():
    eps = bar_stress_history(sigmas, E, sy, H)
    return {**{f"ux{i + 1}": 100 * v for i, v in enumerate(eps)}, "peeq": (sigmas[0] - sy) / H}
