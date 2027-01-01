"""Cantilever whose tip rests on a spring
Source: stiffnesses add up: d = F / (k + 3EI/L^3), with Timoshenko shear (kappa from Cowper 1966)"""
from numerics import *  # noqa: E402,F403

L, h, F, k, E, nu = 200.0, 10.0, 100.0, 100.0, 200000.0, 0.3
I, A, G = h ** 4 / 12, h * h, E / (2 * (1 + nu)); GA = 10 * (1 + nu) / (12 + 11 * nu) * G * A
def out(d): return {"uz_tip": -d, "spring_N": k * d, "root_N": F - k * d, "root_Nmm": (F - k * d) * L}
def formula(): return out(F / (k + 1 / (L ** 3 / (3 * E * I) + L / GA)))
def independent():
    B = Beam(L, 40, E * I, 1.0, GA=GA); B.K[-2, -2] += k; return out(-B.static(B.point(L, -F))[-2])
