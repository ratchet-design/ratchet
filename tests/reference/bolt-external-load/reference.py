"""Preloaded joint under a separating load below opening
Source: joint diagram (VDI 2230 / Shigley ch. 8): load factor kb/(kb+kc), separation at preload/(1-factor)"""
import numpy as np
from numerics import *  # noqa: E402,F403
from bolt_joint import *  # noqa: E402,F403

def formula(): return {"bolt_N": preload + phi * 2000.0, "clamp_N": preload - (1 - phi) * 2000.0}
def independent(): b, c = state(2000.0); return {"bolt_N": b, "clamp_N": c}
