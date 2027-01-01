from build123d import Box, Cylinder, Pos
part = (Pos(0, 0, 2.5) * (Cylinder(30, 5) - Cylinder(20, 5))) & (Pos(15, 15, 2.5) * Box(30, 30, 5))
