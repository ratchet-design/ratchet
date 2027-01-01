"""Closed surface meshes of STEP parts as test input of the volume mesher, one bench/surfaces/<name>.npz each.

  pixi run --frozen --manifest-path <the app's pixi.toml> python fastmesh/bench/surfaces.py [--div 30] [--curv 0] <part.step> ...

Arrays: P float64 (n, 3) mm; T int32 (m, 3), oriented outward; h float64 (n,) wanted size; solid int32 (m,); fid int32 (m,)
CAD face from 1. The size is the diagonal of the part / div, as in the comparison with Gmsh.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--div", type=float, default=30)
    a.add_argument("--curv", type=int, default=0)
    a.add_argument("parts", nargs="+")
    a = a.parse_args()
    from build123d import import_step
    from fastmesh.fast import own_surf
    os.makedirs(os.path.join(HERE, "surfaces"), exist_ok=True)
    for f in a.parts:
        s = import_step(f)
        size = float(f"{s.bounding_box().diagonal / a.div:.3g}")
        r = own_surf.surface(s, size, a.curv)
        name = os.path.splitext(os.path.basename(f))[0]
        np.savez_compressed(os.path.join(HERE, "surfaces", name + ".npz"), **{k: r[k] for k in ("P", "T", "h", "solid", "fid")})
        print(f"{name}: size {size:g}, {len(r['P'])} points, {len(r['T'])} triangles {r['note']}", flush=True)


if __name__ == "__main__":
    main()
