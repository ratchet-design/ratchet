from build123d import Box, Cylinder, Pos
part = (Pos(0, 0, 2.5) * (Cylinder(40, 5) - Cylinder(20, 5))) & (Pos(20, 20, 2.5) * Box(40, 40, 5))
