"""Simply supported orthotropic plate under pressure
Source: Navier's double series for the specially orthotropic plate (Timoshenko and Woinowsky-Krieger, ch. 11)"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, b, h, rho = 200.0, 150.0, 2.0, 1.6e-9
E1, E2, n12, G12 = 135000.0, 10000.0, 0.3, 5000.0
d = 1 - n12 * n12 * E2 / E1
D11, D22, D12, D66 = E1 * h ** 3 / 12 / d, E2 * h ** 3 / 12 / d, n12 * E2 * h ** 3 / 12 / d, G12 * h ** 3 / 12
H = D12 + 2 * D66

p = 0.001
def formula():
    w = 0.0
    for m in range(1, 60, 2):
        for n in range(1, 60, 2):
            q = 16 * p / (np.pi ** 2 * m * n)
            D = np.pi ** 4 * (D11 * (m / a) ** 4 + 2 * H * (m * n / a / b) ** 2 + D22 * (n / b) ** 4)
            w += q / D * np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2)
    return {"uz_mid": -w}
def independent():
    K, M, Kg, ev, load = plate_ritz(a, b, D11, D22, D12, D66, rho * h, n=9)
    return {"uz_mid": -ev(np.linalg.solve(K, load(p)), a / 2, b / 2)}
