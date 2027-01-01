"""The CNC check without dfm_native (fleet case ceb34e71c2b9: 25 to 90 s on a block of 13,000 triangles): the NumPy box tree
gives the results of dfm_native and of a plain test of every triangle, and a large part does not take long.
Usage (from app/): pixi run python tests/test_dfm_perf.py   Exit 1 on any failure."""
import sys, time
import numpy as np
import testkit  # noqa: F401
from build123d import Box, Cylinder, Pos, Rot
import dfm

fails = 0
def check(name, ok, got=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  {got}" if got != "" else "")); fails += not ok

def plain(G, O, D, hit):  # every ray against every triangle, with the tolerances of dfm_native.c: (nearest distance, distance of the triangle hit[i])
    v0, e1, e2 = G.tri[:, 0], G.tri[:, 1] - G.tri[:, 0], G.tri[:, 2] - G.tri[:, 0]; out = []
    for o, d, k in zip(O, D, hit):
        L = np.linalg.norm(d); d = d / L; p = np.cross(d, e2); det = (e1 * p).sum(1)
        with np.errstate(all="ignore"):
            w = o - v0; u = (w * p).sum(1) / det; q = np.cross(w, e1); v = (q @ d) / det; t = (e2 * q).sum(1) / det
            t = np.where((abs(det) > 1e-12) & (u >= -1e-9) & (u <= 1 + 2e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-5), t, np.inf)
        out.append((t.min() / L, t[k] / L if k >= 0 else np.inf))
    return np.array([x[0] for x in out]), np.array([x[1] for x in out])

def without_native(f):
    old = dfm._load_native; dfm._load_native = lambda: None
    try: return f()
    finally: dfm._load_native = old

# a long block with bores through it and a deep pocket: long thin triangles beside small ones
part = Box(200, 60, 40) - Pos(60, 0, 10) * Box(30, 20, 30)
for x in (-80, -50, -20, 10): part -= Pos(x, 5, 0) * Cylinder(6, 60)
part -= Pos(0, -20, 0) * Rot(0, 90, 0) * Cylinder(3, 220)
solid = part.solids()[0]
N = without_native(lambda: dfm.Geo(solid)); check("without the library the NumPy path runs", not N._c_mesh)

rng = np.random.default_rng(3); p, n, _, _ = N.samples(400); ax = np.vstack([np.eye(3), -np.eye(3)])
O = np.vstack([p - 1e-5 * n, rng.uniform(-120, 120, (300, 3)), N.V[rng.integers(0, len(N.V), 200)]])  # the last start on vertices, straight along the walls: ties and grazing rays
D = np.vstack([-n, rng.normal(size=(300, 3)) * 7, ax[rng.integers(0, 6, 200)]])
d1, h1 = N.ray(O, D); d0, dk = plain(N, O, D, h1); near = lambda a, b: np.allclose(a, b, rtol=1e-9, atol=1e-9)
check("NumPy ray: distance and triangle as a test of every triangle", near(d0, d1) and near(d0, dk), f"{len(O)} rays, {int((h1 >= 0).sum())} hit")
check("NumPy ray_any: as a test of every triangle", np.array_equal(N.ray_any(O, D), np.isfinite(d0)))
one = np.array([N.ray_any(o, d)[0] for o, d in zip(O[-300:], D[-300:])])
check("many rays at once give what one ray at a time gives", np.array_equal(N.ray_any(O, D)[-300:], one))
check("a ray without a direction hits nothing", N.ray(np.zeros((1, 3)), np.zeros((1, 3)))[1][0] == -1 and not N.ray_any(np.zeros((1, 3)), np.zeros((1, 3)))[0])

b = {"process_key": "cnc_3axis", "material": "6061-T6"}; run = lambda s: dfm.check_part(s, dfm.limits(b), b, None)
r_np = without_native(lambda: run(solid))
G = dfm.Geo(solid)
if G._c_mesh:
    d2, h2 = G.ray(O, D); check("dfm_native ray: the same triangles and distances", np.array_equal(h1, h2) and near(d1, d2), f"{int((h1 != h2).sum())} differ")
    check("dfm_native ray_any and cnc_reach: the same", np.array_equal(G.ray_any(O, D), N.ray_any(O, D)) and np.array_equal(G.cnc_reach(p, n, ax), N.cnc_reach(p, n, ax)))
    check("the CNC check says the same with and without the library", repr(run(solid)) == repr(r_np), f"{len(r_np[0])} findings")
else: print("SKIP dfm_native: no C compiler here")

# a block with 24 long bores: 24,000 long thin triangles. The old grid took 14 s of processor time for these rays, the tree takes 1.4 s
big = Box(200, 120, 60)
big -= [Pos(0, y, z) * Rot(0, 90, 0) * Cylinder(4, 300) for y in np.linspace(-50, 50, 8) for z in (-20, 0, 20)]
B = without_native(lambda: dfm.Geo(big.solids()[0])); p, n, _, _ = B.samples()
t = time.process_time(); d, h = B.ray(p - 1e-5 * n, -n); r = B.cnc_reach(p, n, ax); t = time.process_time() - t
check("a large block: the rays of the CNC check take under 6 s of processor time without the library", len(B.T) >= 10000 and t < 6, f"{len(B.T)} triangles, {len(p)} points, {t:.1f} s")
print("ALL PASS" if not fails else f"{fails} FAILED"); sys.exit(bool(fails))
