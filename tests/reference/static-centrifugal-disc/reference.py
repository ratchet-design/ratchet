"""Rotating annular disc
Source: Timoshenko & Goodier art. 32 (rotating discs, plane stress)"""
from numerics import *  # noqa: E402,F403

a, b, E, nu, rho, w = 25.0, 100.0, 200000.0, 0.3, 7.85e-9, 1000.0
def formula():
    k = rho * w * w / 4
    return {"hoop_bore": k * ((3 + nu) * b * b + (1 - nu) * a * a), "ur_rim": b / E * k * ((1 - nu) * b * b + (3 + nu) * a * a)}
def independent():
    at = radial(a, b, E, nu, "plane_stress", rho_w2=rho * w * w)
    return {"hoop_bore": at(a)[2], "ur_rim": at(b)[0]}
