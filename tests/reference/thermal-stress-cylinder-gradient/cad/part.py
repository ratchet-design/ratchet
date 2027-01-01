from build123d import Cylinder, Box, Pos
part = (Cylinder(40, 5) - Cylinder(20, 5)) & (Pos(20, 20, 0) * Box(40, 40, 5))
