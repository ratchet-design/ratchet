from build123d import Box, Cylinder, Pos, Align
part = Box(120, 40, 5, align=(Align.MIN, Align.MIN, Align.MIN)) - Pos(60, 20, 2.5) * Cylinder(5, 5)
