"""Tank wall under water pressure
Source: cantilever with a triangular load: M = q b h^3 / 6, w = q b h^5 / (30 E I) + slope x (H - h) (Roark, Table 8.1), plus shear"""
import numpy as np
from numerics import *  # noqa: E402,F403

H, h, b, t, q, E, nu = 400.0, 300.0, 20.0, 20.0, 9.81e-3, 200000.0, 0.3
I, A, G = b * t ** 3 / 12, b * t, E / (2 * (1 + nu)); GA = 10 * (1 + nu) / (12 + 11 * nu) * G * A
def formula():
    w = q * b * h ** 5 / (30 * E * I) + q * b * h ** 4 / (24 * E * I) * (H - h) + q * b * h ** 3 / (6 * GA)
    return {"ux_top": w, "floor_N": q * b * h * h / 2, "floor_Nmm": q * b * h ** 3 / 6}
def independent():
    n = 400; B = Beam(H, n, E * I, 1.0, GA=GA); F = np.zeros(2 * n + 2)
    for e in range(n):
        for z, w in zip(*gauss(3, e * B.h, (e + 1) * B.h)): s = z / B.h - e; p = q * b * max(0.0, h - z) * w; F[2 * e] += p * (1 - s); F[2 * e + 2] += p * s
    z = np.arange(n + 1) * B.h; return {"ux_top": B.static(F)[-2], "floor_N": F[0::2].sum(), "floor_Nmm": F[0::2] @ z}
