"""Two blocks pressed together
Source: uniaxial compression: uz = p * 2H / E, contact force = p * A"""
import numpy as np
from numerics import *  # noqa: E402,F403

p, H, A, E = 100.0, 10.0, 100.0, 200000.0
def formula(): return {"uz_top": -p * 2 * H / E, "normal_N": p * A}
def independent():
    k = E * A / H
    return {"uz_top": -2 * (p * A / k), "normal_N": p * A}
