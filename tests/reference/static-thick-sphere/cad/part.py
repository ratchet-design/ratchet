from build123d import Box, Sphere, Pos
part = (Sphere(40) - Sphere(20)) & (Pos(20, 20, 20) * Box(40, 40, 40))
