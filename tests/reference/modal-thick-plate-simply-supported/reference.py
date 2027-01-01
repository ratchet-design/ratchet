"""Thick square plate on simple supports (the NAFEMS FV52 plate)
Source: Exact 3D elasticity by separation of variables (as Srinivas, Rao and Rao, J. Sound Vib. 12 (1970) 187; paper not opened). The in-plane mode is sqrt(G/rho)/(2a)"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, h, E, nu, rho = 10000.0, 1000.0, 200000.0, 0.3, 8e-9
G, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
def exact(m, n, ne=8):
    al, be = m * np.pi / a, n * np.pi / a
    N = 3 * (2 * ne + 1)
    K, M = np.zeros((N, N)), np.zeros((N, N))
    le = h / ne
    g, w = gauss(4)
    for e in range(ne):
        idx = [3 * (2 * e + j) + c for j in range(3) for c in range(3)]
        for s, wi in zip(g, w):
            sh = np.array([s * (s - 1) / 2, 1 - s * s, s * (s + 1) / 2])
            d = np.array([s - 0.5, -2 * s, s + 0.5]) * 2 / le
            Z = np.zeros((3, 9))
            B = np.zeros((6, 9))
            for j in range(3):
                U, V, W = 3 * j, 3 * j + 1, 3 * j + 2
                B[0, U], B[1, V], B[2, W] = -al * sh[j], -be * sh[j], d[j]
                B[3, U], B[3, V] = be * sh[j], al * sh[j]
                B[4, U], B[4, W] = d[j], al * sh[j]
                B[5, V], B[5, W] = d[j], be * sh[j]
                Z[0, U] = Z[1, V] = Z[2, W] = sh[j]
            D = np.diag([2 * G] * 3 + [G] * 3)
            D[:3, :3] += lam
            dv = wi * le / 2
            K[np.ix_(idx, idx)] += B.T @ D @ B * dv
            M[np.ix_(idx, idx)] += rho * Z.T @ Z * dv
    return float(np.sqrt(eigh(K, M, eigvals_only=True, subset_by_index=[0, 0])[0]) / (2 * np.pi))
def mindlin(m, n):
    al, be, D, S = m * np.pi / a, n * np.pi / a, E * h ** 3 / (12 * (1 - nu * nu)), 5.0 / 6.0 * G * h
    K = np.array([[S * (al * al + be * be), S * al, S * be], [S * al, D * (al * al + (1 - nu) / 2 * be * be) + S, D * (1 + nu) / 2 * al * be],
                  [S * be, D * (1 + nu) / 2 * al * be, D * ((1 - nu) / 2 * al * al + be * be) + S]])
    M = np.diag([rho * h, rho * h ** 3 / 12, rho * h ** 3 / 12])
    return float(np.sqrt(eigh(K, M, eigvals_only=True)[0]) / (2 * np.pi))
shear = float(np.sqrt(G / rho) / (2 * a))
def formula(): return {"f1": exact(1, 1), "f2": exact(1, 2), "f4": shear, "f6": exact(2, 2)}
def independent(): return {"f1": mindlin(1, 1), "f2": mindlin(1, 2), "f4": shear, "f6": mindlin(2, 2)}
