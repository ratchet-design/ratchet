"""L-shaped tube cantilever loaded out of its plane: bending and torsion together
Source: Castigliano: P a^3/3EI + P b^3/3EI + P a b^2/GJ; Roark, Formulas for Stress and Strain, ch. 8"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, b, P, E, nu, D, d = 400.0, 300.0, 500.0, 200000.0, 0.3, 30.0, 26.0
I = np.pi * (D ** 4 - d ** 4) / 64
J, G = 2 * I, E / (2 * (1 + nu))
def formula(): return {"uz_C": -(P * a ** 3 / (3 * E * I) + P * b ** 3 / (3 * E * I) + P * a * b * b / (G * J)), "torque_A": P * b}
def independent():
    xa, wa = gauss(4, 0, a)
    xb, wb = gauss(4, 0, b)
    bend = (wa @ (a - xa) ** 2 + wb @ (b - xb) ** 2) * P / (E * I)
    return {"uz_C": -(bend + wa.sum() * b * P * b / (G * J)), "torque_A": np.cross([a, b, 0], [0, 0, P])[0]}
