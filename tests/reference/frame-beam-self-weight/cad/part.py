# The beam as a solid: 2000 long, 20 wide (y), 40 high (z). frame.py solves setup.json and does not read this file.
from build123d import Box, Pos
part = Pos(1000, 0, 0) * Box(2000, 20, 40)
