"""Pin load across a strip through a hole
Source: Cantilever with a point load at x=170 (Roark table 8.1 case 1a) plus Cowper shear"""
from numerics import *  # noqa: E402,F403

F, a, W, t, E, nu = 200.0, 170.0, 40.0, 5.0, 200000.0, 0.3
I, A, G = t * W ** 3 / 12, W * t, E / (2 * (1 + nu))
kap = 10 * (1 + nu) / (12 + 11 * nu)
def formula():
    x = 100.0
    return {"sxx_edge": -F * (a - 50) * (W / 2) / I, "uy_100": F * x * x * (3 * a - x) / (6 * E * I) + F * x / (kap * G * A)}
def independent():
    B = Beam(200.0, 200, E * I, 1.0, GA=kap * G * A)
    u = B.static(B.point(a, F))
    return {"sxx_edge": -abs(B.moment(u, 50.0)) * (W / 2) / I, "uy_100": u[2 * B.node(100.0)]}
