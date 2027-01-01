"""The simply supported orthotropic plate of orthotropic-plate-modes (solid) and orthotropic-shell-modes (shell)."""
import numpy as np
from numerics import plate_ritz, sym_modes

a, b, h, rho = 200.0, 150.0, 2.0, 1.6e-9
E1, E2, n12, G12 = 135000.0, 10000.0, 0.3, 5000.0
d = 1 - n12 * n12 * E2 / E1
D11, D22, D12, D66 = E1 * h ** 3 / 12 / d, E2 * h ** 3 / 12 / d, n12 * E2 * h ** 3 / 12 / d, G12 * h ** 3 / 12
H = D12 + 2 * D66

def all_modes():
    return sorted(np.pi / 2 * np.sqrt((D11 * (m / a) ** 4 + 2 * H * (m * n / a / b) ** 2 + D22 * (n / b) ** 4) / (rho * h)) for m in range(1, 8) for n in range(1, 8))
def formula(): return {f"f{i + 1}": float(v) for i, v in enumerate(all_modes()[:3])}
def independent():
    K, M, Kg, ev, load = plate_ritz(a, b, D11, D22, D12, D66, rho * h, n=9)
    f = np.sqrt(sym_modes(K, M)[0][:3]) / (2 * np.pi)
    return {f"f{i + 1}": float(v) for i, v in enumerate(f)}
