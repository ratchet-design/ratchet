"""The preloaded M5 joint of the three bolt cases."""
import numpy as np

E, L, preload = 200000.0, 20.0, 2500.0
kb = E * np.pi / 4 * (0.9 * 5) ** 2 / L
kc = E * np.pi * (10.0 ** 2 - 5.5 ** 2) / 4 / L
phi = kb / (kb + kc)
def state(F):
    """Bolt and clamp force for the external force F by growing it in small steps."""
    b, c = preload, preload
    for dF in np.full(4000, F / 4000):
        share = phi if c > 0 else 1.0
        b, c = b + share * dF, max(c - (1 - share) * dF, 0.0)
    return b, c
