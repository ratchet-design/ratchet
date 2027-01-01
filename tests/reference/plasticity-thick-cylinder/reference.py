"""Thick cylinder partly yielded by internal pressure
Source: Hill, The Mathematical Theory of Plasticity (1950), ch. 5; Nadai's von Mises plane-strain solution with plastic zone radius c"""
import numpy as np
from numerics import *  # noqa: E402,F403

E, nu, sy, a, b, p = 200000.0, 0.3, 250.0, 20.0, 40.0, 150.0
k = 2 * sy / np.sqrt(3)
c = brentq(lambda c_: k * (np.log(c_ / a) + 0.5 * (1 - c_ * c_ / b / b)) - p, a, b)
st_b = k * c * c / b / b

def formula():
    u, sa, sb = radial_plastic(a, b, E, nu, sy, [p])[0]
    return {"ur_outer": u, "hoop_outer": sb, "hoop_inner": sa}
def independent(): return {"ur_outer": (1 - nu * nu) / E * st_b * b, "hoop_outer": st_b, "hoop_inner": -p + k}
