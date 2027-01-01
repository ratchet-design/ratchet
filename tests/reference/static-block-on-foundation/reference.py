"""Block pressed onto an elastic foundation
Source: Winkler foundation: settlement = pressure / stiffness per area"""
import numpy as np
from numerics import *  # noqa: E402,F403

p, k, H, E, A = 2.0, 500.0, 40.0, 200000.0, 400.0
def formula(): return {"uz_base": -p / k, "uz_top": -p / k - p * H / E, "ground_N": p * A}
def independent():  # two springs in series
    u = np.linalg.solve(np.array([[k * A + E * A / H, -E * A / H], [-E * A / H, E * A / H]]), [0, -p * A]); return {"uz_base": u[0], "uz_top": u[1], "ground_N": -k * A * u[0]}
