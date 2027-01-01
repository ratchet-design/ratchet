from build123d import *
# stepped bore: r 30 x 20 deep counterbore over an r 20 through hole. Its concave step edge is a circle (arc length 188 mm) with no
# tool axis; it must not be read as a corner 188 mm deep (limit 63 mm). Clean.
part = Box(100, 100, 40) - Pos(0, 0, 10) * Cylinder(30, 20) - Cylinder(20, 50)
