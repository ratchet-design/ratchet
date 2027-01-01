from build123d import Box, Cylinder, Pos
part = (Pos(0, 0, 50) * (Cylinder(101, 100) - Cylinder(100, 100))) & (Pos(75, 75, 50) * Box(150, 150, 100))
