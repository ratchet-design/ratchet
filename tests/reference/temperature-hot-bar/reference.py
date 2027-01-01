"""Hot bar pulled: stiffness read at its temperature
Source: Hooke's law with E(T) and thermal strain (Boley and Weiner, Theory of Thermal Stresses)"""
import numpy as np
from numerics import *  # noqa: E402,F403

def formula(): return {"ux_end": 100 * (1.2e-5 * 200 + 200 / 100000.0)}
def independent(): return {"ux_end": 100 * (1.2e-5 * 200 + 200 / float(np.interp(220, [20, 220], [200000, 100000])))}
