"""The new-mesh path behind the bench interface: mesh_step(step_path, size_mm) -> {"X": (n, 3), "conn": (m, 10)}.

`conn` is tet10 in Gmsh node order, rows of X. The order of the attempts is the one of contender_fast._mesh_shape:
prism sweep, stepped sweep, then cold_mesher.cold_mesh. The app's Gmsh fallback is not
taken here: a part this path cannot mesh is a failed part. `warm()` does the imports, so they are not timed.
"""


def _read(step_path):
    """The part in a STEP file, read with OCP itself (build123d is no dependency of the mesher)."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    r = STEPControl_Reader()
    if r.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise ValueError(f"the STEP file {step_path} cannot be read")
    r.TransferRoots()
    s = r.OneShape()
    if s is None or s.IsNull():
        raise ValueError(f"the STEP file {step_path} holds no shape")
    return s


def warm():
    from OCP.STEPControl import STEPControl_Reader  # noqa: F401
    from . import cold_mesher, stepped_sweep, sweep_fast  # noqa: F401
    cold_mesher.init_mesher()


def mesh_step(step_path, size_mm):
    from . import cold_mesher, stepped_sweep, sweep_fast
    shape = _read(step_path)
    C, path = None, ""
    for path, attempt in (("sweep", sweep_fast.try_sweep_cold), ("stepped", stepped_sweep.try_stepped_cold)):
        try:
            C = attempt(shape, size_mm, 0)
        except Exception:
            C = None
        if C is not None:
            break
    if C is None:
        C, path = cold_mesher.cold_mesh(shape, size_mm, 0), "cold"
    return {"X": C["X"], "conn": C["conn_gmsh"], "note": path}
