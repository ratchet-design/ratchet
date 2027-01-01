# Mesh, convergence and stress peaks

```json
"mesh": {"size_mm": 2.5, "refine": 1.5, "curvature_pts": 16, "auto_passes": 2,
         "local": [{"faces": [7, 9], "size_mm": 0.8}, {"box": {"x": [10, 20], "z": [0, 4]}, "size_mm": 0.6}]}
```
- `size_mm`: element size of the coarse mesh; the fine mesh is `refine` times finer (above 1, default 1.5).
- `local`: a smaller size on and near CAD `faces` of the part, or in a `box` (an axis left out has no limit; a box also refines other bodies, so use it for a contact zone).
- `curvature_pts`: elements around a full circle on curved faces, for small fillets. Use 0 (off) or 16 and more; lower values do not refine from coarse to fine.
- `split_planes` [{"axis", "at"}]: puts mesh points on a cut through the part, so a probe or region can lie on it.

**It refines by itself.** A full check solves a coarse and a fine mesh. When the `convergence` probes differ by more than `tol_pct`, it runs up to `auto_passes` more passes (default 2, 0 = never, at most 4), each `refine` times finer (sizes in `local` too), until the result is proven or one reason stops it. Each extra pass solves one new mesh. When only the peak stress on a hole or a fillet has not settled, one pass makes the elements smaller on that face alone. When the peak sits on the sharp edge of a held face and nothing else moves, no finer mesh is tried. Do not refine by hand before the first full check has ended. Then read the stop reason in job_results:
- *pass limit*: raise `auto_passes`, or start with a smaller `size_mm`.
- *node limit or memory*: a larger `size_mm` with a `local` size where the stress is.
- *a peak that keeps growing* (singular): no mesh fixes it. It is a sharp inner corner, a held edge, a bolt hole or a point load. Exclude it (below), or model the real fillet.
- *a result still changing*: usually a probe at a bad place; read the stress a little away from the edge, or refine there with `local`.

**Excluding a place from the safety factor.** `criteria.exclude` takes a region, or `{"region": "HOLE", "distance_mm": 3}` = the region and everything within 3 mm of it. `"distance_mm": "auto"` = 0.4 x the mean wall thickness, where the local peak of a notch has practically gone. When a peak beside an edge keeps growing, job_results names the entry to add. Submit the setup again with only `criteria` changed: the stored stresses are judged, nothing is solved again. The size of every zone and the peak inside it stay in the result: tell the user both. Exclude a support, a clamped zone or a point load, never a place only because its stress is too high.

**Contact.** A contact patch needs several elements across it on both sides. When the run does not converge and a patch is too coarse, the engine refines that patch by itself once (`"auto_refine": false` turns it off) and prints the box it used: put it in `local` next time. Where a sharp edge presses on a flat face, the stress can grow without end. In a static run of a ductile part the check finds this, leaves out a narrow strip there and judges the contact pressure in it instead. Do not exclude such an edge by hand; job_results says when the check could not look closer and what to change.

**Submitting again without a new solve.** Only `criteria`, `checks`, `convergence`, `probes`, `combinations`, `fatigue`, `fdm`, `material.yield_MPa`, `mesh.auto_passes` or unused regions changed: the stored stresses are judged. In harmonic, random and shock runs a change of only that block or of the damping needs no new solve either. Anything else is solved again.

**Node limit.** A mesh over the limit is refused after meshing, before the solve: job_status gives the larger `size_mm` to use.
