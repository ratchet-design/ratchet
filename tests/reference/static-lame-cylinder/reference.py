"""Thick cylinder under internal pressure (Lame), plane strain quarter
Source: Lame; Timoshenko & Goodier, Theory of Elasticity, art. 28; Roark table 13.5"""
from numerics import *  # noqa: E402,F403

a, b, p, E, nu = 20.0, 40.0, 100.0, 200000.0, 0.3
def formula():
    k = p * a * a / (b * b - a * a)
    return {"hoop_bore": k * (1 + b * b / a ** 2), "ur_outer": k * (1 + nu) / E * ((1 - 2 * nu) * b + b * b / b)}
def independent():
    at = radial(a, b, E, nu, "plane_strain", p_in=p)
    return {"hoop_bore": at(a)[2], "ur_outer": at(b)[0]}
