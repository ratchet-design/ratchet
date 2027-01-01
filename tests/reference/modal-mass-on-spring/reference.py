"""One mass on a spring
Source: f = sqrt(k/m) / (2 pi)"""
import numpy as np
from numerics import *  # noqa: E402,F403

k, m = 1000 * 100 / 100.0, 1e-5 * 1000
wn = np.sqrt(k / m)
fn = wn / (2 * np.pi)

def formula(): return {"f1": fn}
def independent(): return {"f1": np.sqrt(k / (m + 1e-12 * 1e4 / 3)) / (2 * np.pi)}
