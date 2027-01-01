"""Bar with a fixed temperature on one end and a film on the other
Source: Carslaw & Jaeger / Incropera, one-dimensional conduction: q = dT / (L/k + 1/h)"""
from numerics import *  # noqa: E402,F403

L, k, h, T0, Ta = 0.1, 50.0, 200.0, 100.0, 20.0
def formula():
    q = (T0 - Ta) / (L / k + 1 / h)
    return {"T_end": Ta + q / h, "qx_mid": q}
def independent():
    H = Heat1D(0, L, 20, k, 1.0, 1.0, ("T", T0), ("h", h, Ta))
    T = H.steady()
    return {"T_end": T[-1], "qx_mid": k * (T[9] - T[11]) / (H.x[11] - H.x[9])}
