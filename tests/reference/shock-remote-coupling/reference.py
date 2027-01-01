"""A mass on a kinematic remote coupling, shaken along the bar
Source: u = Sa(fn) / wn^2 of the axial mode; the other five modes of the block have no x movement"""
import numpy as np
from numerics import *  # noqa: E402,F403

E, L, b, m, g0 = 1000.0, 100.0, 10.0, 1e-5 * 1000, 9806.65
sa = lambda f: float(psd_log([[10, 5], [100, 50], [2000, 50]], f))
def formula():
    wn = np.sqrt(E * b * b / L / m); a = sa(wn / 2 / np.pi); u = a * g0 / wn ** 2
    return {"umag": u, "ax": a, "mises": E * u / L, "effective_mass": 100.0}
def independent():  # x y z and the rotations of the block's centre, 5 mm behind the end of the beam (G = E/2, torsion constant of a square 0.1406 b^4)
    I = b ** 4 / 12; K = np.diag([E * b * b / L] + [12 * E * I / L ** 3] * 2 + [E / 2 * 0.1406 * b ** 4 / L] + [4 * E * I / L] * 2); k = 6 * E * I / L ** 2
    K[1, 5] = K[5, 1] = -k; K[2, 4] = K[4, 2] = k
    T = np.eye(6); T[1, 5] = -b / 2; T[2, 4] = b / 2  # movement of the beam's end from that of the centre
    r = 1 / np.sqrt([m] * 3 + [m * b * b / 6] * 3); w2, V = np.linalg.eigh(r[:, None] * (T.T @ K @ T) * r); V = r[:, None] * V; part = m * V[0]
    a = np.array([sa(np.sqrt(w) / 2 / np.pi) for w in w2]); q = part * a * g0 / w2; u = np.linalg.norm(np.linalg.norm(V[:3] * q, axis=0))
    return {"umag": u, "ax": np.linalg.norm(V[0] * part * a), "mises": E * np.linalg.norm(V[0] * q) / L, "effective_mass": 100 * (part ** 2).sum() / m}
