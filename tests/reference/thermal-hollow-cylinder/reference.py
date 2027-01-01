"""Pipe wall with a film inside and outside
Source: Carslaw & Jaeger / Incropera, one-dimensional conduction: film and wall resistances in series"""
import numpy as np
from numerics import *  # noqa: E402,F403

a, b, k, hi, ho, Ti, To = 0.02, 0.04, 15.0, 500.0, 50.0, 200.0, 20.0
def formula():
    R = 1 / (hi * a) + np.log(b / a) / k + 1 / (ho * b)
    q = (Ti - To) / R
    return {"T_in": Ti - q / (hi * a), "T_out": To + q / (ho * b)}
def independent():
    T = Heat1D(a, b, 100, k, 1.0, 1.0, ("h", hi, Ti), ("h", ho, To), kind="cylinder").steady()
    return {"T_in": T[0], "T_out": T[-1]}
