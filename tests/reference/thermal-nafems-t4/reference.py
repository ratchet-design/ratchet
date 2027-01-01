"""NAFEMS T4: two-dimensional conduction with convection
Source: NAFEMS T4, target 18.3 C at point E https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t4.htm"""
import numpy as np
from numerics import *  # noqa: E402,F403

from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
k, h, W, H = 52.0, 750.0, 0.6, 1.0
def formula(): return {"T_E": 18.3}
def independent():
    d = 0.005
    nx, ny = round(W / d), round(H / d)
    ident = lambda i, j: j * (nx + 1) + i
    A, b = lil_matrix(((nx + 1) * (ny + 1),) * 2), np.zeros((nx + 1) * (ny + 1))
    for j in range(ny + 1):
        for i in range(nx + 1):
            p = ident(i, j)
            if j == 0: A[p, p], b[p] = 1.0, 100.0; continue
            wx, wy = (0.5 if i in (0, nx) else 1.0), (0.5 if j == ny else 1.0)
            for q, g in ((ident(i - 1, j) if i else None, k * wy), (ident(i + 1, j) if i < nx else None, k * wy),
                         (ident(i, j - 1), k * wx), (ident(i, j + 1) if j < ny else None, k * wx)):
                if q is not None: A[p, p] += g; A[p, q] -= g
            if i == nx: A[p, p] += h * d * wy
            if j == ny: A[p, p] += h * d * wx
    T = spsolve(A.tocsr(), b)
    return {"T_E": T[ident(nx, round(0.2 / d))]}
