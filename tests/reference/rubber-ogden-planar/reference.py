"""ogden rubber, planar stretch to about 2
Source: Ogden, Proc. R. Soc. A 326 (1972), fit to Treloar's data"""
from numerics import *  # noqa: E402,F403

formula, independent = rubber_case('ogden', {'mu': [0.63, 0.0012, -0.01], 'alpha': [1.3, 5.0, -2.0]}, 'planar', 621.1990383838886, 0.985371)
