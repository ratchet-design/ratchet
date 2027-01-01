from build123d import *
# bent sheet L, t=2: centreline (0,0) -> (50,0) -> arc R=6 round (50,0), so with a sharp corner at both of its ends, no true bend -> up to z=50, width 30 along y
with BuildLine() as cl:
    Line((0, 0), (44, 0)); RadiusArc((44, 0), (50, 6), 6); Line((50, 6), (50, 50))
with BuildSketch(Plane.XZ) as sk:
    trace(cl.line, line_width=2)
part = extrude(sk.sketch, amount=-30)
