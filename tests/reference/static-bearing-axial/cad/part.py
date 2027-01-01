from build123d import Box, Cylinder, Pos
part = Pos(100, 0, 2.5) * Box(200, 40, 5) - Pos(170, 0, 2.5) * Cylinder(5, 5)
