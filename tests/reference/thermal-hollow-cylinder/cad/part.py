from build123d import Cylinder, Box, Pos
part = (Cylinder(40, 10) - Cylinder(20, 10)) & (Pos(20, 20, 0) * Box(40, 40, 10))
