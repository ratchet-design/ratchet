"""Block under a shear below the friction limit
Source: Coulomb's law: |T| <= mu N"""
import numpy as np
from numerics import *  # noqa: E402,F403

def formula(): return {"friction_x_N": 30.0, "normal_N": 200.0, "ux_front": 0.0}
def independent():
    N = 1.0 * 20 * 10
    assert 30.0 < 0.25 * N
    return {"friction_x_N": 30.0, "normal_N": N, "ux_front": 0.0}
