"""Thin cylinder under internal pressure, shell elements, quarter model
Source: Thin-shell membrane theory (hoop stress p R/t, radial growth p R_i R_mid/(E t)); Timoshenko & Woinowsky-Krieger, Theory of Plates and Shells, ch. 15"""
from numerics import *  # noqa: E402,F403

a, t, p, E, nu = 100.0, 1.0, 1.0, 200000.0, 0.3
def formula(): return {"hoop": p * a / t, "u_radial": p * a * (a + t / 2) / (E * t)}
def independent():
    at = radial(a, a + t, E, nu, "plane_stress", p_in=p)
    return {"hoop": at(a)[2], "u_radial": at(a + t / 2)[0]}
