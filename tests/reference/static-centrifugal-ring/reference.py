"""Thin rotating ring
Source: Timoshenko, Strength of Materials II, rotating rings and discs; section mean of sigma_theta = rho w^2 (a^2+ab+b^2)/3 (from radial equilibrium)"""
from numerics import *  # noqa: E402,F403

a, b, E, nu, rho, w = 99.0, 101.0, 200000.0, 0.3, 7.85e-9, 1000.0
def formula():
    sa = rho * w * w / 4 * ((3 + nu) * b * b + (1 - nu) * a * a)
    return {"hoop_mean": rho * w * w * (a * a + a * b + b * b) / 3, "ur_inner": a * sa / E}
def independent():
    at = radial(a, b, E, nu, "plane_stress", rho_w2=rho * w * w)
    r, gw = gauss(8, a, b)
    return {"hoop_mean": sum(k * at(x)[2] for x, k in zip(r, gw)) / (b - a), "ur_inner": at(a)[0]}
