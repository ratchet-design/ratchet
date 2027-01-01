"""mooney-rivlin rubber, biaxial stretch to about 1.5
Source: Mooney (1940); Rivlin (1948)"""
from numerics import *  # noqa: E402,F403

formula, independent = rubber_case('mooney_rivlin', {'C10': 0.16, 'C01': 0.04}, 'biaxial', 400.0, 0.684156)
