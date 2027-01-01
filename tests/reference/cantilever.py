"""The steel cantilever 200 x 10 x 5 mm of the harmonic, transient, shock and random cases, with its first five modes."""
import numpy as np
from numerics import Beam

L, b, h, E, nu, rho = 200.0, 10.0, 5.0, 200000.0, 0.3, 7.85e-9
EI, mA = E * b * h ** 3 / 12, rho * b * h
BL = np.array([1.875104, 4.694091, 7.854757, 10.995541, 14.137168])
SG = np.array([0.7340955, 1.018467, 0.9992245, 1.000034, 0.9999986])
PHIL = 2.0 * np.array([1, -1, 1, -1, 1])
WN = BL ** 2 / L ** 2 * np.sqrt(EI / mA)
GP = 2 * SG / BL * PHIL          # participation times tip value of each mode
PF = PHIL ** 2 / (mA * L)        # tip value squared over modal mass
def fe(n=60): return Beam(L, n, EI, mA)
