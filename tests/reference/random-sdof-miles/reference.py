"""One mass on a spring under white base noise (Miles)
Source: Miles (1954): grms = sqrt(pi/2 fn Q W)"""
import numpy as np
from numerics import *  # noqa: E402,F403

k, m = 1000 * 100 / 100.0, 1e-5 * 1000
wn = np.sqrt(k / m)
fn = wn / (2 * np.pi)

z, W, g0 = 0.02, 0.01, 9806.65
def formula():
    a = np.sqrt(np.pi / 2 * fn * W / (2 * z))
    u = a * g0 / wn ** 2
    return {"ax_rms": a, "ux_rms": u, "sxx_rms": 1000 * u / 100}
def independent():
    f = log_grid(5, 500, 200000)
    r = f / fn
    den = (1 - r * r) ** 2 + (2 * z * r) ** 2
    a = np.sqrt(np.trapezoid(W * (1 + (2 * z * r) ** 2) / den, f))
    u = np.sqrt(np.trapezoid(W * g0 ** 2 / (wn ** 4 * den), f))
    return {"ax_rms": a, "ux_rms": u, "sxx_rms": 1000 * u / 100}
