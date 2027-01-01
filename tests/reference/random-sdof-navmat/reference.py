"""One mass on a spring under the NAVMAT screening profile
Source: NAVMAT P-9492 profile, 6.06 grms (document not opened; the value follows from the breakpoints)"""
import numpy as np
from numerics import *  # noqa: E402,F403

k, m = 1000 * 100 / 100.0, 1e-5 * 1000
wn = np.sqrt(k / m)
fn = wn / (2 * np.pi)

z, g0 = 0.02, 9806.65
P = [[20, 0.01], [80, 0.04], [350, 0.04], [2000, 0.007]]
def area(f1, w1, f2, w2):
    n = np.log(w2 / w1) / np.log(f2 / f1)
    return w1 * f1 * np.log(f2 / f1) if abs(n + 1) < 1e-9 else w1 / f1 ** n * (f2 ** (n + 1) - f1 ** (n + 1)) / (n + 1)
def response(npts):
    f = log_grid(20, 2000, npts)
    r = f / fn
    den = (1 - r * r) ** 2 + (2 * z * r) ** 2
    S = psd_log(P, f)
    return float(np.sqrt(np.trapezoid(S * (1 + (2 * z * r) ** 2) / den, f))), float(np.sqrt(np.trapezoid(S * g0 ** 2 / (wn ** 4 * den), f)))
def formula():
    a, u = response(400000)
    return {"input_grms": float(np.sqrt(sum(area(P[i][0], P[i][1], P[i + 1][0], P[i + 1][1]) for i in range(3)))), "ax_rms": a, "ux_rms": u}
def independent():
    f = np.linspace(20, 2000, 2000001)
    r = f / fn
    H = (k + 2j * z * np.sqrt(k * m) * 2 * np.pi * f) / (k - m * (2 * np.pi * f) ** 2 + 2j * z * np.sqrt(k * m) * 2 * np.pi * f)
    S = psd_log(P, f)
    rel = (H - 1) / (-(2 * np.pi * f) ** 2) * g0
    return {"input_grms": float(np.sqrt(np.trapezoid(S, f))), "ax_rms": float(np.sqrt(np.trapezoid(S * np.abs(H) ** 2, f))), "ux_rms": float(np.sqrt(np.trapezoid(S * np.abs(rel) ** 2, f)))}
