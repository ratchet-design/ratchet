"""yeoh rubber, biaxial stretch to about 1.5
Source: Yeoh, Rubber Chem. Technol. 66 (1993)"""
from numerics import *  # noqa: E402,F403

formula, independent = rubber_case('yeoh', {'C10': 0.17, 'C20': -0.0017, 'C30': 4e-05}, 'biaxial', 340.000170000085, 0.45037799999999995)
