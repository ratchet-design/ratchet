"""Simply supported beam against a sloped spectrum
Source: modes n=1,3,5 of a pinned beam (Blevins), participation times mid-span value 4/(n pi), srss"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, b, h, E, rho, g0 = 200.0, 10.0, 5.0, 200000.0, 7.85e-9, 9806.65
EI, mA = E * b * h ** 3 / 12, rho * b * h
SP = [[100, 10], [1000, 100], [10000, 100]]
def formula():
    u, c = [], []
    for n in (1, 3, 5, 7):
        w = (n * np.pi / L) ** 2 * np.sqrt(EI / mA)
        q = 4 / (n * np.pi) * float(psd_log(SP, w / (2 * np.pi))) * g0 / w ** 2 if w / (2 * np.pi) <= 10000 else 0.0
        u.append(q)
        c.append(q * (n * np.pi / L) ** 2)
    return {"uz_mid": float(np.linalg.norm(u)), "sxx_mid": float(E * h / 2 * np.linalg.norm(c))}
def independent():
    B = Beam(L, 200, EI, mA, left="pinned", right="pinned")
    om, S = B.modes()
    r = -B.base_load()
    u, c = [], []
    for n in range(8):
        f = om[n] / (2 * np.pi)
        if f > 10000: continue
        q = (S[:, n] @ r) * float(psd_log(SP, f)) * g0 / om[n] ** 2
        u.append(q * S[200, n])
        c.append(q * B.moment(S[:, n], L / 2) / EI)
    return {"uz_mid": float(np.linalg.norm(u)), "sxx_mid": float(E * h / 2 * np.linalg.norm(c))}
