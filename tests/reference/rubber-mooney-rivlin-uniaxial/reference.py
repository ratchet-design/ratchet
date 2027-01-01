"""mooney-rivlin rubber, uniaxial stretch to about 2
Source: Mooney (1940); Rivlin (1948)"""
from numerics import *  # noqa: E402,F403

formula, independent = rubber_case('mooney_rivlin', {'C10': 0.16, 'C01': 0.04}, 'uniaxial', 400.0, 0.63)
