"""Bolt preload alone
Source: joint diagram (VDI 2230 / Shigley ch. 8): load factor kb/(kb+kc), separation at preload/(1-factor)"""
import numpy as np
from numerics import *  # noqa: E402,F403
from bolt_joint import *  # noqa: E402,F403

def formula(): return {"bolt_N": preload, "clamp_N": preload}
def independent(): b, c = state(0.0); return {"bolt_N": b, "clamp_N": c}
