from build123d import Box, Pos, Sphere
part = (Pos(0, 0, 9.999) * Sphere(10)) & (Pos(5, 5, 4.999) * Box(10, 10, 10))
