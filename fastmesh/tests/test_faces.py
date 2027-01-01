"""Every CAD face keeps its own triangles, and every node of a face lies on that face: also faces much narrower than the mesh size, where
the tidying of the surface mesh works (native/fm_surf_tidy.hpp).
Usage: python fastmesh/tests/test_faces.py   (or pytest), with the native libraries built (cd fastmesh && pixi run --frozen build)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fast import kernels, own_surf  # noqa: E402

try:
    import OCP  # noqa: F401
    HAS_OCP = True
except ImportError:
    HAS_OCP = False


def prism(points, length):
    """The polygon through these (x, y), extruded along z."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec
    w = BRepBuilderAPI_MakePolygon()
    for x, y in points:
        w.Add(gp_Pnt(x, y, 0))
    w.Close()
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w.Wire()).Face(), gp_Vec(0, 0, length)).Shape()


def chamfer(width):  # a strip between two walls of a block
    return prism([(0, 0), (60, 0), (60, 40 - width), (60 - width, 40), (0, 40)], 30)


def step(height):  # a strip between two parallel planes
    return prism([(0, 0), (60, 0), (60, 40), (30, 40), (30, 40 - height), (0, 40 - height)], 30)


def flat(depth):  # a cylinder with a flat: a narrow plane strip beside a round wall
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Pnt
    return BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(20, 60).Shape(), BRepPrimAPI_MakeBox(gp_Pnt(20 - depth, -30, -10), gp_Pnt(30, 30, 80)).Shape()).Shape()


def wedge(width):  # a face that runs out to a point, its long sides almost on each other
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt, gp_Vec
    w = BRepBuilderAPI_MakePolygon(gp_Pnt(60, 40 - width, -1), gp_Pnt(60 - width, 40, -1), gp_Pnt(61, 41, -1), True)
    return BRepAlgoAPI_Cut(prism([(0, 0), (60, 0), (60, 40), (0, 40)], 30), BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w.Wire()).Face(), gp_Vec(0, 0, 21)).Shape()).Shape()


def off(shape, size):
    """What is wrong with the surface mesh of this shape: a list of sentences."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as FaceMap
    s = own_surf.surface(shape, size, 0)
    P, T, fid = s["P"], np.asarray(s["T"], np.int64), np.asarray(s["fid"])
    m, out = FaceMap(), []
    TopExp.MapShapes_s(shape, TopAbs_FACE, m)
    pair = lambda e: e.min(-1) * len(P) + e.max(-1)
    sides = pair(T[:, [[0, 1], [1, 2], [2, 0]]])
    if (np.unique(sides, return_counts=True)[1] != 2).any():
        out.append("the surface is not closed")
    key = pair(np.asarray(s["mid_ab"], np.int64))
    order = np.argsort(key)
    mid = s["mid"][order[np.searchsorted(key[order], sides)]]  # per triangle its three midside nodes
    area = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
    for f in range(1, m.Extent() + 1):
        mine = fid == f
        if not mine.any():
            out.append(f"face {f} has no triangle")
            continue
        b, g = Bnd_Box(), GProp_GProps()
        BRepBndLib.AddOptimal_s(m.FindKey(f), b, False, False)
        BRepGProp.SurfaceProperties_s(m.FindKey(f), g)
        lo, hi = b.CornerMin(), b.CornerMax()
        X = np.concatenate([P[T[mine]].reshape(-1, 3), mid[mine].reshape(-1, 3)])
        far = max((np.array([lo.X(), lo.Y(), lo.Z()]) - X).max(), (X - [hi.X(), hi.Y(), hi.Z()]).max())
        if far > 1e-3 * size:  # what the app allows (app/meshers.py, read)
            out.append(f"face {f} has a node {far:.3g} mm outside")
        if area[mine].sum() < 0.85 * g.Mass():
            out.append(f"face {f} has {area[mine].sum():.3g} of {g.Mass():.3g} mm2")
    return out


@unittest.skipUnless(HAS_OCP and kernels.load("fm_surf") is not None, "needs OCP and the built fm_surf")
class NarrowFaces(unittest.TestCase):
    def check(self, shape):
        for size in (8.0, 8.0 / 1.5):  # the two levels of a full check
            with self.subTest(size=size):
                self.assertEqual(off(shape, size), [])

    def test_chamfer(self):
        self.check(chamfer(0.05))

    def test_step(self):
        self.check(step(0.09))

    def test_flat_on_a_cylinder(self):
        self.check(flat(0.00005))

    def test_chamfer_that_ends(self):
        self.check(wedge(0.05))


if __name__ == "__main__":
    unittest.main(verbosity=2)
