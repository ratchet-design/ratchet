from build123d import Box, Cylinder, Pos, Rot, Align, fillet
T = 10  # tab thickness along the tube axis (x)
A0 = (Align.MIN, Align.MIN, Align.MIN)
AZ = (Align.CENTER, Align.CENTER, Align.MIN)
# Hollow tube: outer r25, bore r20, length 100 along x, spanning x in [-50, 50]
part = Pos(-50, 0, 0) * Rot(0, 90, 0) * Cylinder(25, 100, align=AZ)
# Tab plate: x 0..T, y -20..20, z 10..95
part = part + Pos(0, -20, 10) * Box(T, 40, 85, align=A0)
part = part - Pos(-50, 0, 0) * Rot(0, 90, 0) * Cylinder(20, 100, align=AZ)
# Pin hole r7 at y0, z75
part = part - Pos(T / 2, 0, 75) * Rot(0, 90, 0) * Cylinder(7, 40)
# Full-perimeter weld fillet r10: every edge where the tab meets the tube's outer surface (r = 25)
def weld(e):
    p = e.position_at(0.5)
    return -0.1 < p.X < T + 0.1 and abs((p.Y ** 2 + p.Z ** 2) ** 0.5 - 25) < 0.05 and p.Z > 10
edges = part.edges().filter_by(weld)
assert len(edges) == 4, len(edges)
part = fillet(edges, 10)
