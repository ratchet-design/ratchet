from build123d import Box, Cylinder, Pos, Rot
part = (Pos(60, 0, -10) * Rot(90, 0, 0) * Cylinder(10, 14)) & (Pos(60, 0, -5) * Box(20, 14, 10))
