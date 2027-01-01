"""neo-hookean rubber, uniaxial stretch to about 2
Source: Treloar (1943); Rivlin (1948)"""
from numerics import *  # noqa: E402,F403

formula, independent = rubber_case('neo_hooke', {'C10': 0.2}, 'uniaxial', 400.0, 0.7)
