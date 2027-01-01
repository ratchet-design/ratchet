"""Beam bent past first yield toward a plastic hinge
Source: moment-curvature of a rectangle, perfect plasticity: kappa / kappa_y = 1 / sqrt(3 - 2 M / My) (Timoshenko, Strength of Materials II, sec. 9)"""
import numpy as np
from numerics import *  # noqa: E402,F403

E, sy, b, h, L = 200000.0, 250.0, 10.0, 10.0, 50.0
M = 1.3 * sy * b * h * h / 6
ky = 2 * sy / (E * h)
def formula(): return {"uz1": -ky / np.sqrt(3 - 2 * 1.3) * L * L / 2}
def independent(): return {"uz1": -FibreBeam(b, h, E, sy, 0.0).to_moment(M, 0.01) * L * L / 2}
