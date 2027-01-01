"""Strength of a ply pulled at 30 degrees to its fibres
Source: Tsai-Wu and maximum stress for plane stress, Abaqus Analysis User's Manual, "Plane stress orthotropic failure measures"; ply strengths: NCAMP CAM-RP-2010-002 (AS4/8552)"""
import numpy as np
from numerics import *  # noqa: E402,F403

Xt, Xc, Yt, Yc, S12, s, th = 1995.8, 1397.6, 63.9, 267.9, 91.6, 100.0, np.pi / 6
def formula():
    c, n = np.cos(th), np.sin(th); s1, s2, t = s * c * c, s * n * n, -s * n * c
    a = s1 ** 2 / (Xt * Xc) + s2 ** 2 / (Yt * Yc) + (t / S12) ** 2 - s1 * s2 / np.sqrt(Xt * Xc * Yt * Yc)
    b = s1 * (1 / Xt - 1 / Xc) + s2 * (1 / Yt - 1 / Yc)
    tw, ms = 2 / (b + np.sqrt(b * b + 4 * a)), min(Xt / s1, Yt / s2, S12 / abs(t))
    return {"sf": min(tw, ms), "sf_max_stress": ms, "s2": s2, "t12": t}
def independent():  # the load is raised until the ply breaks: no solved quadratic, the stresses turned as a tensor
    c, n = np.cos(th), np.sin(th); R = np.array([[c, n], [-n, c]]); P = R @ np.diag([s, 0.0]) @ R.T
    F = np.diag([1 / (Xt * Xc), 1 / (Yt * Yc), 1 / S12 ** 2]); F[0, 1] = F[1, 0] = -np.sqrt(F[0, 0] * F[1, 1]) / 2; f = np.array([1 / Xt - 1 / Xc, 1 / Yt - 1 / Yc, 0.0])
    v = np.array([P[0, 0], P[1, 1], P[0, 1]])
    def raised(broken):
        lo, hi = 0.0, 1e3
        for _ in range(80):
            mid = (lo + hi) / 2; lo, hi = (lo, mid) if broken(mid * v) else (mid, hi)
        return lo
    tw, ms = raised(lambda q: f @ q + q @ F @ q >= 1), raised(lambda q: q[0] >= Xt or q[0] <= -Xc or q[1] >= Yt or q[1] <= -Yc or abs(q[2]) >= S12)
    return {"sf": min(tw, ms), "sf_max_stress": ms, "s2": v[1], "t12": v[2]}
