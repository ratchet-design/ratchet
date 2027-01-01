from build123d import Box, Cylinder, Pos
part = Cylinder(150, 1.5) & (Pos(75, 75, 0) * Box(150, 150, 1.5))
