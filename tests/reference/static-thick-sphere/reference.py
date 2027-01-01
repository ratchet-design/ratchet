"""Thick sphere under internal pressure, one eighth
Source: Timoshenko & Goodier, Theory of Elasticity, art. 136"""
from numerics import *  # noqa: E402,F403

a, b, p, E, nu = 20.0, 40.0, 100.0, 200000.0, 0.3
def formula():
    st = p * (2 * a ** 3 + b ** 3) / (2 * (b ** 3 - a ** 3))
    return {"mises_bore": st + p, "ur_bore": p * a ** 3 / (E * (b ** 3 - a ** 3)) * ((1 - 2 * nu) * a + (1 + nu) * b ** 3 / (2 * a * a))}
def independent():
    u, sr, st = radial(a, b, E, nu, "sphere", p_in=p)(a)
    return {"mises_bore": st - sr, "ur_bore": u}
