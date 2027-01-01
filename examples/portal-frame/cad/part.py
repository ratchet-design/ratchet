# The tubes (30 x 2) as one solid, ends cut square at the joints. frame.py solves setup.json and does not read this file.
from build123d import Plane, Solid, Vector
A, B, C, D = Vector(0, 0, 0), Vector(0, 0, 500), Vector(500, 0, 500), Vector(500, 0, 0)

def tubes(radius):
    a, b, c = (Solid.make_cylinder(radius, (q - p).length, Plane(origin=p, z_dir=(q - p).normalized())) for p, q in ((A, B), (B, C), (D, C)))
    return a + b + c

part = tubes(15) - tubes(13)
