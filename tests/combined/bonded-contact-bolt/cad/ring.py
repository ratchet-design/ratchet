from build123d import Box, Cylinder, Pos
part = (Pos(0, 0, 16) * (Cylinder(14, 8) - Cylinder(10, 8))) & (Pos(10, 10, 10) * Box(20, 20, 20))
