from build123d import Box, Cylinder, Pos
part = (Pos(0, 0, 5) * (Cylinder(10, 10) - Cylinder(5.5, 10))) & (Pos(10, 10, 10) * Box(20, 20, 20))
