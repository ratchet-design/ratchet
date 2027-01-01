from build123d import Align, Cylinder
z = (Align.CENTER, Align.CENTER, Align.MIN)
part = Cylinder(40, 20, align=z) - Cylinder(20, 20, align=z)
