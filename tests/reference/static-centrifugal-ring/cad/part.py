from build123d import Box, Cylinder, Pos
part = (Pos(0, 0, 2.5) * (Cylinder(101, 5) - Cylinder(99, 5))) & (Pos(60, 60, 2.5) * Box(120, 120, 5))
