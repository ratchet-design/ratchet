"""Cantilever with a remote end moment
Source: Euler-Bernoulli pure bending: ML^2/2EI and Mc/I (exact away from the ends)"""
from numerics import *  # noqa: E402,F403

L, b, h, M, E = 200.0, 10.0, 10.0, 10000.0, 200000.0
I = b * h ** 3 / 12
def formula(): return {"uz_tip": -M * L * L / (2 * E * I), "sxx_mid": M * (h / 2) / I}
def independent():
    B = Beam(L, 20, E * I, 1.0)
    u = B.static(B.point(L, 0.0, -M))
    return {"uz_tip": u[-2], "sxx_mid": abs(E * B.curvature(u, 100.0) * h / 2)}
