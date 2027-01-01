"""Base-excited cantilever under white noise
Source: Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes), integrated over the spectrum"""
import numpy as np
from numerics import *  # noqa: E402,F403
from cantilever import *  # noqa: E402,F403

z, W0, g0 = 0.02, 0.01, 9806.65
F = np.unique(np.concatenate([log_grid(20, 2000, 3000), *[np.linspace(x * 0.85, x * 1.15, 600) for x in (101.9, 638.6, 1788.0)]]))
F = F[(F >= 20) & (F <= 2000)]
def rms(u):
    a = g0 - (2 * np.pi * F) ** 2 * u
    return {"az_rms": float(np.sqrt(np.trapezoid(W0 * np.abs(a / g0) ** 2, F))), "uz_rms": float(np.sqrt(np.trapezoid(W0 * np.abs(u) ** 2, F)))}
def formula():
    W = 2 * np.pi * F[:, None]
    return rms((-g0 * GP / (WN ** 2 - W ** 2 + 2j * z * WN * W)).sum(axis=1))
def independent():
    B = fe()
    om, S = B.modes()
    om, S = om[:8], S[:, :8]
    q = S.T @ (B.base_load() * g0)
    W = 2 * np.pi * F[:, None]
    return rms((q * S[-2] / (om ** 2 - W ** 2 + 2j * z * om * W)).sum(axis=1))
