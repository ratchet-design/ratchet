from build123d import Box, Cylinder, Pos
part = (Pos(0, 10, 0.1) * Cylinder(10, 0.2)) & (Pos(5, 5, 0.1) * Box(10, 10, 0.2))
