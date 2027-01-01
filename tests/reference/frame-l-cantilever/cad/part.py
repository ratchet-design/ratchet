# The tubes (30 x 2) as one solid, ends cut square at the joint. frame.py solves setup.json and does not read this file.
from build123d import Plane, Solid, Vector
A, B, C = Vector(0, 0, 0), Vector(400, 0, 0), Vector(400, 300, 0)

def tubes(radius):
    a, b = (Solid.make_cylinder(radius, (q - p).length, Plane(origin=p, z_dir=(q - p).normalized())) for p, q in ((A, B), (B, C)))
    return a + b

part = tubes(15) - tubes(13)
