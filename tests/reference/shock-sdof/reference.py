"""One mass on a spring against a shock spectrum
Source: u = Sa(fn) / wn^2"""
import numpy as np
from numerics import *  # noqa: E402,F403

k, m = 1000 * 100 / 100.0, 1e-5 * 1000
wn = np.sqrt(k / m)
fn = wn / (2 * np.pi)

g0 = 9806.65
def out(sa):
    u = sa * g0 / wn ** 2
    return {"ux": u, "ax": sa, "sxx": 1000 * u / 100}
def formula(): return out(float(psd_log([[10, 5], [100, 50], [2000, 50]], fn)))
def independent(): return out(5 * (fn / 10) ** (np.log(50 / 5) / np.log(100 / 10)))
