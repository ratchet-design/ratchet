"""neo-hookean rubber, biaxial stretch to about 1.5
Source: Treloar (1943); Rivlin (1948)"""
from numerics import *  # noqa: E402,F403

formula, independent = rubber_case('neo_hooke', {'C10': 0.2}, 'biaxial', 400.0, 0.5473250000000001)
