"""Cantilever with a tip force
Source: Timoshenko beam: PL^3/3EI + PL/(kappa G A), kappa=10(1+nu)/(12+11nu) (Cowper 1966)"""
from numerics import *  # noqa: E402,F403

L, b, h, F, E, nu = 200.0, 10.0, 10.0, 100.0, 200000.0, 0.3
I, A, G = b * h ** 3 / 12, b * h, E / (2 * (1 + nu))
kap = 10 * (1 + nu) / (12 + 11 * nu)
def formula(): return {"uz_tip": -(F * L ** 3 / (3 * E * I) + F * L / (kap * G * A)), "sxx_mid": F * (L - 100) * (h / 2) / I}
def independent():
    B = Beam(L, 40, E * I, 1.0, GA=kap * G * A)
    u = B.static(B.point(L, -F))
    return {"uz_tip": u[-2], "sxx_mid": abs(B.moment(u, 100.0)) * h / 2 / I}
