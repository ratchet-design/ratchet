"""Column that buckles under its own weight
Source: Greenhill: (q L)cr = 7.8373 E I / L^2 (Timoshenko and Gere, Theory of Elastic Stability, 2.12)"""
import numpy as np
from numerics import *  # noqa: E402,F403

L, h, E, q = 400.0, 10.0, 200000.0, 7.85e-9 * 9.81e6 * 100
def formula(): return {"factor": 7.8373 * E * h ** 4 / 12 / (q * L ** 3)}
def independent():
    B = Beam(L, 60, E * h ** 4 / 12, 1.0); return {"factor": B.buckling(lambda z: q * (L - z))[0]}
