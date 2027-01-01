from build123d import Box, Cylinder, Pos
part = (Pos(0, 0, 5) * (Cylinder(40, 10) - Cylinder(20, 10))) & (Pos(20, 20, 5) * Box(40, 40, 10))
