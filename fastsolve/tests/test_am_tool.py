"""fastsolve.am: STL I/O, voxel C3D10 build meshes, overhang supports, native *INHERENT STRAIN decks (FSEIG001),
end-to-end fastsolve.exe builds, cantilever calibration and pre-warp compensation, and the CLI.

Run:
    python -m pytest -q fastsolve/tests/test_am_tool.py
"""
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import fastsolve.am as am  # noqa: E402
from fastsolve.am.stl import _cell_solid_surface  # noqa: E402
from test_am_memory import _fsmesh_want  # noqa: E402

THREADS = 2


# --- 1. STL I/O ------------------------------------------------------------------------------------------------------

def _tri_set(mesh, nd=6):
    t = np.round(mesh.triangles, nd)
    # a triangle up to cyclic rotation of its corners (winding kept)
    out = set()
    for tri in t:
        k = int(np.lexsort(tri.T[::-1])[0])
        out.add(tuple(np.roll(tri, -k, axis=0).ravel()))
    return out


def test_stl_roundtrip_binary_ascii(tmp_path):
    box = am.make_box_stl(4.0, 3.0, 2.0, origin=(1.0, -2.0, 0.5), subdivisions=(2, 2, 2))
    assert len(box.vertices) == 26 and len(box.faces) == 48 and am.is_watertight(box)
    assert box.volume() == pytest.approx(24.0)
    for binary in (True, False):
        p = am.write_stl(tmp_path / f"box_{binary}.stl", box, binary=binary)
        r = am.read_stl(p)
        assert len(r.vertices) == 26 and len(r.faces) == 48, "watertight dedup lost or merged vertices"
        assert am.is_watertight(r) and r.volume() == pytest.approx(24.0, rel=1e-6)
        assert _tri_set(r) == _tri_set(box)
        np.testing.assert_allclose(np.linalg.norm(r.normals, axis=1), 1.0, atol=1e-12)
    # binary STL whose 80-byte header starts with "solid " (common in exporters)
    data = bytearray((tmp_path / "box_True.stl").read_bytes())
    data[:80] = b"solid box exported by a CAD tool".ljust(80, b" ")
    p = tmp_path / "solid_header_binary.stl"
    p.write_bytes(bytes(data))
    r = am.read_stl(p)
    assert len(r.faces) == 48 and len(r.vertices) == 26 and am.is_watertight(r)
    # ASCII with wrong stored normals and mixed case: normals are recomputed from the winding
    tris = box.triangles.tolist()
    txt = ["solid wrong\n"] + [
        "facet normal 0 0 1\n outer loop\n" + "".join(f"  VERTEX {float(v[0])!r} {float(v[1])!r} {float(v[2])!r}\n" for v in t)
        + " endloop\nendfacet\n" for t in tris] + ["endsolid wrong\n"]
    p = tmp_path / "wrong_normals.stl"
    p.write_text("".join(txt))
    r = am.read_stl(p)
    assert r.name == "wrong"
    c = r.triangles.mean(1) - r.vertices.mean(0)
    assert np.all(np.einsum("ij,ij->i", r.normals, c) > 0), "recomputed normals must point outward"
    # zero-area triangle: zero normal, no NaN
    deg = am.STLMesh(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]]), np.array([[0, 1, 2]]))
    assert np.all(deg.normals == 0.0)
    am.write_stl(tmp_path / "deg.stl", deg)


def test_analytic_parts_closed():
    for m in (am.make_l_bracket_stl(subdivisions=1), am.make_l_bracket_stl(subdivisions=3),
              am.make_sloped_wall_stl(6, 4, 6, 30), am.make_sloped_wall_stl(6, 4, 6, 60), am.make_cantilever_stl()):
        assert am.is_watertight(m), m.name
        assert m.volume() > 0
    lb = am.make_l_bracket_stl(subdivisions=2)
    assert lb.volume() == pytest.approx(8 * 12 * 8 + 16 * 6 * 8)
    assert lb.bounds[0].tolist() == [0, 0, 0] and lb.bounds[1].tolist() == [24, 8, 12]
    w = am.make_sloped_wall_stl(6, 4, 6, 60)
    nz = w.normals[w.normals[:, 0] > 0.1, 2]
    assert nz.min() == pytest.approx(-np.sin(np.deg2rad(60)))


# --- 2. voxelizer + C3D10 mesher --------------------------------------------------------------------------------------

def test_layer_alignment():
    box = am.make_box_stl(6.0, 4.0, 5.0, origin=(0, 0, 3.0))
    m = am.voxelize_and_mesh(box, voxel_size=1.0, layer_thickness=1.25)
    assert m.n_layers == 4 and m.spacing[2] == pytest.approx(1.25) and m.z_shift == pytest.approx(-3.0)
    assert m.part_voxel_grid.sum() == 6 * 4 * 4
    m = am.voxelize_and_mesh(box, voxel_size=(1.0, 2.0), n_layers=5)
    assert m.n_layers == 5 and m.spacing.tolist() == [1.0, 2.0, 1.0] and m.part_voxel_grid.sum() == 6 * 2 * 5
    zc = np.unique(np.round(m.nodes[m.part_node_mask, 2], 9))
    np.testing.assert_allclose(zc, np.arange(11) * 0.5)
    for k, eids in enumerate(m.layer_eids, start=1):
        z = m.nodes[m.elements[eids - 1] - 1, 2]
        assert z.min() >= (k - 1) - 1e-12 and z.max() <= k + 1e-12
    # layer thickness that does not divide the height: ceil, top layer partially empty
    m = am.voxelize_and_mesh(box, voxel_size=1.0, layer_thickness=2.0)
    assert m.n_layers == 3 and m.part_voxel_grid[:, :, :2].all() and m.part_voxel_grid[:, :, 2].all()


def _exposed_quad_area(mesh):
    """Surface area of the union of active voxels (from the element centroids)."""
    xs = np.unique(np.round(mesh.nodes[:, 0], 9))[::2]
    ys = np.unique(np.round(mesh.nodes[:, 1], 9))[::2]
    zs = np.unique(np.round(mesh.nodes[:, 2], 9))[::2]
    c = mesh.nodes[mesh.elements[:, :4] - 1].mean(1)
    ijk = np.stack([np.searchsorted(a, c[:, i]) - 1 for i, a in enumerate((xs, ys, zs))], axis=1)
    act = np.zeros((len(xs) - 1, len(ys) - 1, len(zs) - 1), dtype=bool)
    act[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    d = [np.diff(xs), np.diff(ys), np.diff(zs)]
    pad = np.pad(act, 1)
    area = 0.0
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        fa = np.einsum("i,j->ij", d[o[0]], d[o[1]])
        for s in (-1, 1):
            nb = np.roll(pad, -s, axis=ax)[1:-1, 1:-1, 1:-1]
            exposed = (act & ~nb)
            area += float(np.einsum("ijk,ij->", np.moveaxis(exposed, ax, 2), fa))
    return area


def test_mesh_positive_jacobian_and_conformity():
    m = am.voxelize_and_mesh(am.make_l_bracket_stl(subdivisions=2), voxel_size=2.0, layer_thickness=2.0)
    assert am.verify_positive_jacobians(m.nodes, m.elements) > 0
    X = m.nodes[m.elements - 1]
    # straight edges: every mid-edge node at its edge midpoint
    for k, (a, b) in enumerate(am.mesher.C3D10_EDGES):
        np.testing.assert_allclose(X[:, 4 + k], 0.5 * (X[:, a] + X[:, b]), atol=1e-12)
    # one mid node per corner pair, shared by every element on that edge
    pairs = np.concatenate([np.sort(m.elements[:, [a, b]], axis=1) for a, b in am.mesher.C3D10_EDGES])
    mids = np.concatenate([m.elements[:, 4 + k] for k in range(6)])
    up, inv = np.unique(pairs, axis=0, return_inverse=True)
    first = np.full(len(up), -1)
    first[inv[::-1]] = mids[::-1]
    assert np.array_equal(first[inv], mids), "an edge has two different mid-edge nodes"
    # faces: each shared by <= 2 tets; the unshared ones tile exactly the outer surface of the voxel union
    faces = np.concatenate([np.sort(m.elements[:, list(f)], axis=1) for f in ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))])
    uf, cnt = np.unique(faces, axis=0, return_counts=True)
    assert cnt.max() == 2
    P = m.nodes[uf[cnt == 1] - 1]
    area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum()
    assert area == pytest.approx(_exposed_quad_area(m), rel=1e-12), "hanging (non-conforming) faces"
    # every node is used
    assert np.array_equal(np.unique(m.elements), np.arange(1, m.n_nodes + 1))


def test_baseplate_nbot_and_groups():
    m = am.voxelize_and_mesh(am.make_box_stl(8.0, 6.0, 4.0), voxel_size=2.0, layer_thickness=2.0, n_base_layers=2,
                             base_height=3.0, base_margin=1)
    assert m.base_height == 3.0 and len(m.base_eids) == 5 * (4 + 2) * (3 + 2) * 2
    zb = m.nodes[m.nbot_nids - 1, 2]
    assert np.all(zb == -3.0) and len(m.nbot_nids) == (2 * 6 + 1) * (2 * 5 + 1)
    assert m.nodes[m.elements[m.base_eids - 1] - 1, 2].max() <= 1e-12
    assert sum(len(a) for a in m.layer_eids) + len(m.base_eids) + m.n_support_elems == m.n_elems
    assert m.n_support_elems == 0
    pe = np.concatenate(m.layer_eids)
    pn = np.zeros(m.n_nodes, bool)
    pn[m.elements[pe - 1].ravel() - 1] = True
    assert np.array_equal(m.part_node_mask, pn)
    P = m.nodes[pn]
    assert P.min(0).tolist() == [0, 0, 0] and P.max(0).tolist() == [8, 6, 4]


@pytest.mark.parametrize("dims,dofs_b", [((20.0, 6.0, 4.0), (2, 3)), ((6.0, 20.0, 4.0), (1, 3))])
def test_321_support(dims, dofs_b):
    m = am.voxelize_and_mesh(am.make_box_stl(*dims), voxel_size=2.0, layer_thickness=2.0)
    (na, da), (nb, db), (nc, dc) = m.support_321
    assert da == (1, 2, 3) and db == dofs_b and dc == (3,)
    pa, pb, pc = m.nodes[[na - 1, nb - 1, nc - 1]]
    assert pa[2] == pb[2] == pc[2] == 0.0
    assert pa[:2].tolist() == [0.0, 0.0]
    assert np.linalg.norm(pb - pa) == pytest.approx(np.hypot(dims[0], dims[1]))
    assert 0.5 * np.linalg.norm(np.cross(pc - pa, pb - pa)) > 0.25 * dims[0] * dims[1]
    assert m.part_node_mask[[na - 1, nb - 1, nc - 1]].all()


# --- 3. overhang supports ---------------------------------------------------------------------------------------------

def test_sloped_wall_supports():
    for ang, expect in ((0.0, False), (30.0, False), (44.0, False), (60.0, True)):
        m = am.voxelize_and_mesh(am.make_sloped_wall_stl(6.0, 4.0, 6.0, ang), voxel_size=1.0, layer_thickness=1.0)
        sup = m.support_voxel_grid
        assert bool(sup.any()) == expect, ang
        if expect:
            assert not (sup & m.part_voxel_grid).any()
            # every support column reaches the plate and stops right under the part
            for i, j in zip(*np.nonzero(sup.any(axis=2))):
                col = np.nonzero(sup[i, j])[0]
                assert col.min() == 0 and m.part_voxel_grid[i, j, col.max() + 1]
                assert np.all(np.diff(col) == 1)
            # all supports sit beyond the wall's foot print (x > 6)
            xs = m.origin[0] + (np.nonzero(sup)[0] + 0.5) * m.spacing[0]
            assert xs.min() > 6.0


def test_l_bracket_and_shelf_supports():
    m = am.voxelize_and_mesh(am.make_l_bracket_stl(subdivisions=1), voxel_size=2.0, layer_thickness=2.0)
    sup = m.support_voxel_grid
    exp = np.zeros_like(sup)
    exp[4:, :, :3] = True          # under the arm: x in [8, 24], z in [0, 6]
    assert np.array_equal(sup, exp) and m.n_support_elems == 5 * 96
    # supports from a ceiling down to a lower shelf of the same part stop on the shelf
    xs, ys, zs = np.arange(0, 13, 1.0), np.arange(0, 5, 1.0), np.arange(0, 9, 1.0)
    xc, zc = xs[:-1] + 0.5, zs[:-1] + 0.5
    inside = (zc[None, None, :] < 2) | (xc[:, None, None] < 4) | (zc[None, None, :] > 6)
    shelf = _cell_solid_surface(xs, ys, zs, np.broadcast_to(inside, (12, 4, 8)).copy(), "shelf")
    assert am.is_watertight(shelf)
    m = am.voxelize_and_mesh(shelf, voxel_size=1.0, layer_thickness=1.0)
    sup = m.support_voxel_grid
    assert sup[4:, :, 2:6].all() and sup.sum() == 8 * 4 * 4
    assert not am.voxelize_and_mesh(shelf, 1.0, 1.0, enable_supports=False).support_voxel_grid.any()


def test_support_deck_semantics(tmp_path):
    m = am.voxelize_and_mesh(am.make_l_bracket_stl(), voxel_size=2.0, layer_thickness=2.0)
    nl = m.n_layers
    # default: one step per layer (strain-free ADD + ramped strain, birth breakpoint at t = 1e-7), plus the cut-off
    d1 = am.generate_am_deck(m, tmp_path / "one", "IN718", support_stiffness_fraction=0.10)
    txt1 = Path(d1.deck_path).read_text()
    # default fast I/O: the mesh goes to mesh.fsmesh (FSMESH01) behind *MESH BINARY
    assert d1.steps_per_layer == 1 and d1.binary_mesh and d1.fsmesh_path == tmp_path / "one" / "mesh.fsmesh"
    assert "*MESH BINARY, FILE=mesh.fsmesh\n" in txt1 and "*NODE\n" not in txt1
    assert not d1.plastic and d1.plastic_curve == () and "*PLASTIC" not in txt1
    assert "*AMPLITUDE, NAME=BIRTH_BP\n0.0, 0.0, 1e-7, 0.0, 1.0, 1.0\n" in txt1.split("*STEP")[0]
    st1 = txt1.split("*STEP")[1:]
    assert len(st1) == d1.n_steps == nl + 1 and d1.as_built_step == nl and d1.cutoff_step == nl + 1
    assert d1.step_kinds == [f"layer:{k}" for k in range(1, nl + 1)] + ["cutoff"]
    assert "REMOVE\nL2, S2, L3, S3, L4, L5, L6\n" in st1[0] and "STEP=1\n" in st1[0]
    assert st1[1].startswith(", NLGEOM, INC=100\n*STATIC\n1.0, 1.0, 1e-9, 1.0\n")
    assert "*MODEL CHANGE, TYPE=ELEMENT, ADD\nL2, S2\n" in st1[1]
    assert f"*CLOAD, AMPLITUDE=BIRTH_BP\n{int(m.nbot_nids[0])}, 1, 0.0\n" in st1[1]
    assert "*INHERENT STRAIN, FILE=build.fseig, STEP=2, RAMP=YES\n" in st1[1]
    assert "*MODEL CHANGE, TYPE=ELEMENT, ADD\nL4\n" in st1[3] and "STEP=4, RAMP=YES" in st1[3]
    assert "REMOVE\nBASE, SUPPORTS\n*BOUNDARY, OP=NEW\n" in st1[-1]
    # small strain: strain-free birth is not allowed, so the layer is added WITH STRAIN and there is no breakpoint
    d0 = am.generate_am_deck(m, tmp_path / "lin", "IN718", nlgeom=False)
    t0 = Path(d0.deck_path).read_text()
    assert "BIRTH_BP" not in t0 and "ADD=WITH STRAIN\nL2, S2\n" in t0 and ", NLGEOM" not in t0
    with pytest.raises(ValueError):
        am.generate_am_deck(m, tmp_path / "bad", steps_per_layer=3)
    # legacy: a birth step and a strain step per layer
    di = am.generate_am_deck(m, tmp_path, "IN718", support_stiffness_fraction=0.10, steps_per_layer=2)
    txt = Path(di.deck_path).read_text()
    E = am.MATERIALS["IN718"].E
    assert f"*MATERIAL, NAME=MSUP\n*ELASTIC\n{0.1 * E:.10g}, 0.29\n" in txt
    assert "*SOLID SECTION, ELSET=SUPPORTS, MATERIAL=MSUP" in txt
    assert "*EXPANSION" not in txt and "*TEMPERATURE" not in txt and "BIRTH_BP" not in txt and "RAMP" not in txt
    steps = txt.split("*STEP")[1:]
    assert len(steps) == di.n_steps == 2 * m.n_layers
    # step 1 removes L2..L6 and S2, S3; layers 2, 3 add Lk and Sk together; the cut-off removes BASE and SUPPORTS
    assert "REMOVE\nL2, S2, L3, S3, L4, L5, L6\n" in steps[0]
    assert "*MODEL CHANGE, TYPE=ELEMENT, ADD\nL2, S2\n" in steps[1]
    assert "*MODEL CHANGE, TYPE=ELEMENT, ADD\nL4\n" in steps[5]
    assert "*INHERENT STRAIN, FILE=build.fseig, STEP=3" in steps[4]
    assert "REMOVE\nBASE, SUPPORTS\n*BOUNDARY, OP=NEW\n" in steps[-1]
    # supports carry no inherent strain: no support element in build.fseig
    b = Path(di.fseig_path).read_bytes()
    n = struct.unpack_from("<I", b, 8)[0]
    rec = np.frombuffer(b, dtype=[("eid", "<i8"), ("e", "<f8", (6,))], offset=16 + 16 * n)
    assert n == m.n_layers and not np.isin(rec["eid"], m.support_eids).any()
    assert np.array_equal(np.sort(rec["eid"]), np.sort(m.part_eids))


def test_fsmesh_writer_bytes_and_deck(tmp_path):
    m = am.voxelize_and_mesh(am.make_l_bracket_stl(), voxel_size=2.0, layer_thickness=2.0)
    p = am.write_fsmesh(tmp_path / "m.fsmesh", m, compact=False)
    b = p.read_bytes()
    nsets = ["NBOT", "NA", "NB", "NC"]
    elsets = ["BASE"] + [f"{t}{k}" for k in range(1, m.n_layers + 1) for t, a in
                         (("L", m.layer_eids), ("S", m.support_layer_eids)) if len(a[k - 1])] + ["PART", "SUPPORTS"]
    assert b[:40] == struct.pack("<8sIIQQII", b"FSMESH01", 1, 0, m.n_nodes, m.n_elems, 4, len(elsets))
    o = 40
    ref = np.arange(1, m.n_nodes + 1, dtype="<i8").tobytes() + m.nodes.astype("<f8").tobytes() \
        + np.arange(1, m.n_elems + 1, dtype="<i8").tobytes() + m.elements.astype("<i8").tobytes()
    assert b[o:o + len(ref)] == ref
    o += len(ref)
    want = _fsmesh_want(m)
    for name in nsets + elsets:
        ids = np.asarray(want[name], dtype="<i8")
        rec = struct.pack("<IQ", len(name), len(ids)) + name.encode("ascii") + ids.tobytes()
        assert b[o:o + len(rec)] == rec, name
        o += len(rec)
    assert o == len(b)
    r = am.read_fsmesh(p)
    assert np.array_equal(r["nodes"], m.nodes) and np.array_equal(r["elements"], m.elements)
    assert np.array_equal(r["node_ids"], np.arange(1, m.n_nodes + 1))
    assert list(r["nsets"]) == nsets and list(r["elsets"]) == elsets
    for name in nsets + elsets:
        sets = r["nsets"] if name in nsets else r["elsets"]
        assert np.array_equal(sets[name], np.asarray(want[name])), name
    di = am.generate_am_deck(m, tmp_path / "bin", binary_mesh=True)
    txt = Path(di.deck_path).read_text()
    assert di.fsmesh_path == tmp_path / "bin" / "mesh.fsmesh" and \
        di.fsmesh_path.read_bytes() == am.write_fsmesh(tmp_path / "c.fsmesh", m).read_bytes()  # the compact default
    assert "*MESH BINARY, FILE=mesh.fsmesh\n" in txt
    for kw in ("*NODE\n", "*ELEMENT", "*NSET", "*ELSET"):
        assert kw not in txt, kw
    # binary is the default; the rest of the deck is the ASCII one
    assert Path(am.generate_am_deck(m, tmp_path / "dflt").deck_path).read_text() == txt
    da = am.generate_am_deck(m, tmp_path / "asc", binary_mesh=False)
    asc = Path(da.deck_path).read_text()
    assert da.fsmesh_path is None and not da.binary_mesh and "*NODE\n" in asc and "*MESH BINARY" not in asc
    assert not (tmp_path / "asc" / "mesh.fsmesh").exists()
    assert txt[txt.index("*MATERIAL"):] == asc[asc.index("*MATERIAL"):]


def _relmax(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def test_single_step_matches_two_step(tmp_path, exe):
    strain = (-0.004, -0.003, -0.002, 0.0, 0.0, 0.0)
    lb = am.voxelize_and_mesh(am.make_l_bracket_stl(subdivisions=2), voxel_size=2.0, layer_thickness=2.0)
    cant = am.build_cantilever_mesh()
    for name, m, kw in (("lbracket", lb, dict(cutoff_mode="base_and_supports", scan_rotation_deg=67.0)),
                        ("cantilever", cant, dict(cutoff_mode="supports_only", support_stiffness_fraction=1.0))):
        res = {}
        for spl in (1, 2):
            di = am.generate_am_deck(m, tmp_path / f"{name}{spl}", "Ti6Al4V", strain, steps_per_layer=spl, **kw)
            assert di.n_steps == (m.n_layers + 1 if spl == 1 else 2 * m.n_layers)
            res[spl] = am.run_fastsolve_am(m, di, exe_path=exe, threads=THREADS)
        a, b = res[1], res[2]
        errs = {"u_as_built": _relmax(a.u_as_built, b.u_as_built), "u_cutoff": _relmax(a.u_cutoff, b.u_cutoff),
                "vm_as_built": _relmax(a.vm_as_built, b.vm_as_built), "vm_cutoff": _relmax(a.vm_cutoff, b.vm_cutoff)}
        print(f"{name}: 1 vs 2 steps per layer " + ", ".join(f"{k} {v:.2e}" for k, v in errs.items()))
        assert max(errs.values()) < 1e-5, (name, errs)


def test_run_without_vm(tmp_path, exe):
    m = am.voxelize_and_mesh(am.make_l_bracket_stl(), voxel_size=2.0, layer_thickness=2.0)
    di = am.generate_am_deck(m, tmp_path, "Ti6Al4V")
    full = am.run_fastsolve_am(m, di, exe_path=exe, threads=THREADS)
    nov = am.run_fastsolve_am(m, di, exe_path=exe, threads=THREADS, compute_vm=False)
    assert not (tmp_path / "vm.bin").exists()
    # default write_steps with a cut-off: last2 = as-built + cut-off
    assert full.written_steps == (di.as_built_step, di.cutoff_step) == nov.written_steps
    assert full.u.shape[0] == 2 and full.vm.shape[0] == 2 and full.metrics["total_steps"] == di.n_steps
    assert nov.vm is None and nov.vm_as_built is None and nov.vm_cutoff is None
    assert nov.max_vm_cutoff is None and nov.max_vm_as_built is None
    assert np.array_equal(nov.u, full.u) and nov.max_disp_cutoff == full.max_disp_cutoff
    vtk = am.export_vtk(m, nov, tmp_path / "nov.vtk").read_text()
    assert "VECTORS U double" in vtk and "SCALARS VM" not in vtk



@pytest.mark.parametrize("plastic", [False, True])
def test_batch_matches_separate_runs(tmp_path, exe, plastic):
    # fastsolve --batch: the same coupon deck solved with two strains in one process gives bit-for-bit the
    # displacements of separate processes, reusing the deck (and the coarse space on the nonlinear path)
    spec = am.CantileverSpec(orientation="x")
    m = am.build_cantilever_mesh(spec)
    di = am.generate_am_deck(m, tmp_path / "deck", "Ti6Al4V", (0.0,) * 6, cutoff=True, cutoff_mode="supports_only",
                             support_stiffness_fraction=spec.support_stiffness_fraction, plastic=plastic)
    kw = dict(exe_path=exe, threads=THREADS, compute_vm=False, write_steps="last")
    strains = [(-0.003, -0.003, -0.003, 0.0, 0.0, 0.0), (-0.004, -0.002, -0.001, 0.0, 0.0, 0.0)]
    ref = []
    for e in strains:
        am.calibrate.write_build_fseig(di.fseig_path, m, e, 0.0)
        ref.append(am.run_fastsolve_am(m, di, **kw).u.copy())
    notes = []
    with am.FastsolveBatch(exe) as b:
        for e in strains:
            am.calibrate.write_build_fseig(di.fseig_path, m, e, 0.0)
            got = am.run_fastsolve_am(m, di, batch=b, **kw)
            notes.append(json.loads((Path(di.deck_path).parent / "summary.json").read_text())["batch"])
            assert np.array_equal(got.u, ref[len(notes) - 1]), (plastic, len(notes))
        assert b.n_jobs == 2 and b.proc.poll() is None
    assert b.proc is None
    print(f"plastic={plastic}: batch notes {notes}")
    assert notes[0].startswith("deck=read model=built") and notes[1].startswith("deck=hit model=rebuilt")
    if plastic:
        assert notes[0].endswith("coarse=built") and notes[1].endswith("coarse=hit")
    os.environ["FS_AM_BATCH"] = "0"
    try:
        assert am.open_batch(exe) is None
    finally:
        del os.environ["FS_AM_BATCH"]

# --- 4. FSEIG001, strain rotation, end-to-end build -------------------------------------------------------------------

def test_fseig_writer_bytes(tmp_path):
    steps = [[(3, (1e-3, 2e-3, 3e-3, 4e-4, 5e-4, 6e-4)), (7, (-1, 0, 1, 0, 0, 0.5))], [],
             [(1, (0.0, 0.0, -2e-3, 0.0, 0.0, 0.0))]]
    p = am.write_fseig(tmp_path / "a.fseig", steps)
    ref = b"FSEIG001" + struct.pack("<II", 3, 0) + struct.pack("<QQ", 0, 2) + struct.pack("<QQ", 2, 0) \
        + struct.pack("<QQ", 2, 1)
    for st in steps:
        for eid, e in st:
            ref += struct.pack("<q6d", eid, *e)
    assert p.read_bytes() == ref
    # (eids, strains) form gives the same bytes
    p2 = am.write_fseig(tmp_path / "b.fseig", [(np.array([3, 7]), np.array([s[1] for s in steps[0]])),
                                                (np.zeros(0, int), np.zeros((0, 6))),
                                                (np.array([1]), np.array([steps[2][0][1]]))])
    assert p2.read_bytes() == ref
    with pytest.raises(ValueError):
        am.write_fseig(tmp_path / "c.fseig", [[(1, (np.nan, 0, 0, 0, 0, 0))]])


def _tensor(e):
    exx, eyy, ezz, exy, eyz, ezx = e
    return np.array([[exx, exy, ezx], [exy, eyy, eyz], [ezx, eyz, ezz]])


def test_rotate_strain_xy():
    e = np.array([-4e-3, -1e-3, 2e-3, 5e-4, -3e-4, 7e-4])
    for ang in (0.0, 30.0, 67.0, 90.0, 213.0):
        r = am.rotate_strain_xy(e, ang)
        t = np.deg2rad(ang)
        R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        np.testing.assert_allclose(_tensor(r), R @ _tensor(e) @ R.T, atol=1e-18)
        assert np.trace(_tensor(r)) == pytest.approx(np.trace(_tensor(e)), abs=1e-18)
        assert np.linalg.det(_tensor(r)) == pytest.approx(np.linalg.det(_tensor(e)), rel=1e-9)
    r90 = am.rotate_strain_xy(e, 90.0)
    np.testing.assert_allclose(r90, [e[1], e[0], e[2], -e[3], e[5], -e[4]], atol=1e-18)
    np.testing.assert_allclose(am.rotate_strain_xy(am.rotate_strain_xy(e, 67), 23), r90, atol=1e-18)
    np.testing.assert_allclose(am.rotate_strain_xy(e, 360.0), e, atol=1e-18)
    ls = am.resolve_layer_strains(e, 3, scan_rotation_deg=67.0)
    np.testing.assert_allclose(ls[2], am.rotate_strain_xy(e, 134.0))
    np.testing.assert_allclose(am.resolve_layer_strains(-2e-3, 2)[1], [-2e-3] * 3 + [0] * 3)
    np.testing.assert_allclose(am.resolve_layer_strains(lambda k: (k * 1e-3, 0, 0), 2)[1], [2e-3, 0, 0, 0, 0, 0])


def test_l_bracket_build_end_to_end(tmp_path, exe):
    stl = am.make_l_bracket_stl(subdivisions=2)
    m = am.voxelize_and_mesh(stl, voxel_size=2.0, layer_thickness=2.0)
    strain = (-0.005, -0.002, -0.002, 0.0, 0.0, 0.0)
    di = am.generate_am_deck(m, tmp_path / "rot", "Ti6Al4V", strain, scan_rotation_deg=67.0)
    np.testing.assert_allclose(di.layer_strains[1], am.rotate_strain_xy(strain, 67.0))
    res = am.run_fastsolve_am(m, di, exe_path=exe, threads=THREADS, write_steps="all")
    assert res.u.shape == (di.n_steps, m.n_nodes, 3) and res.vm.shape == (di.n_steps, m.n_nodes)
    assert res.written_steps == tuple(range(1, di.n_steps + 1))
    assert np.isfinite(res.u).all() and np.isfinite(res.vm).all()
    mt = res.metrics
    print(f"L-bracket (67 deg scan): as-built |u| {mt['max_disp_as_built']:.4f} mm, vm {mt['max_vm_as_built']:.1f} MPa;"
          f" cut-off |u| {mt['max_disp_cutoff']:.4f} mm, vm {mt['max_vm_cutoff']:.1f} MPa; {res.runtime_s:.2f} s")
    assert 0.01 < mt["max_disp_as_built"] < 1.0 and mt["max_disp_cutoff"] > mt["max_disp_as_built"]
    assert mt["max_vm_as_built"] > 100.0 and mt["max_vm_cutoff"] < mt["max_vm_as_built"]
    # plate bottom clamped during the build; 3-2-1 dofs held after the cut-off
    assert np.abs(res.u_as_built[m.nbot_nids - 1]).max() == 0.0
    for n, dofs in m.support_321:
        for d in dofs:
            assert abs(res.u_cutoff[n - 1, d - 1]) < 1e-12
    # the arm tip springs up after the cut-off (supports and plate gone), relative to the pillar
    tip = (m.nodes[:, 0] == 24.0) & (m.nodes[:, 2] == 12.0)
    assert res.u_cutoff[tip, 2].mean() != pytest.approx(res.u_as_built[tip, 2].mean(), abs=1e-3)
    # the scan rotation changes the answer for an anisotropic strain
    di0 = am.generate_am_deck(m, tmp_path / "norot", "Ti6Al4V", strain, scan_rotation_deg=0.0)
    res0 = am.run_fastsolve_am(m, di0, exe_path=exe, threads=THREADS)
    assert np.abs(res0.u_cutoff - res.u_cutoff).max() > 1e-3
    # the default (last2) run holds the same as-built / cut-off fields
    r2 = am.run_fastsolve_am(m, di, exe_path=exe, threads=THREADS)
    assert r2.u.shape[0] == 2 and np.array_equal(r2.u_cutoff, res.u_cutoff)
    assert np.array_equal(r2.u_as_built, res.u_as_built)
    js = am.export_summary_json(res, tmp_path / "summary.json")
    d = json.loads(js.read_text())
    assert d["metrics"]["max_disp_cutoff"] == pytest.approx(mt["max_disp_cutoff"]) and d["n_steps"] == di.n_steps
    vtk = am.export_vtk(m, res, tmp_path / "part.vtk")
    lines = vtk.read_text().splitlines()
    n_part = sum(len(a) for a in m.layer_eids)
    assert lines[0].startswith("# vtk DataFile") and f"CELLS {n_part} {11 * n_part}" in lines
    i = lines.index(f"CELL_TYPES {n_part}")
    assert set(lines[i + 1:i + 1 + n_part]) == {"24"}
    assert any(s.startswith("POINT_DATA") for s in lines) and "VECTORS U double" in lines
    # with every step written, any 1-based step exports
    assert am.export_vtk(m, res, tmp_path / "s1.vtk", step=1).read_text().startswith("# vtk")


# --- 5. calibration -------------------------------------------------------------------------------------------------

def _rel(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)) / np.abs(np.asarray(b))


@pytest.mark.parametrize("mode,truth,x0,max_evals", [
    ("isotropic", [-0.003], [-0.001], 4),
    ("in_plane_isotropic", [-0.004, -0.0015], [-0.001, -0.001], 5),
])
def test_calibrate_single_cantilever(tmp_path, exe, mode, truth, x0, max_evals):
    e6 = am.calibrate.params_to_strain(truth, mode)
    meas = am.simulate_cantilever_profile(e6, am.CantileverSpec(orientation="x"), work_dir=tmp_path / "truth",
                                          exe_path=exe, threads=THREADS)
    assert meas[0][0] == 0.0 and meas[0][-1] == 36.0 and len(meas[0]) > 10
    r = am.calibrate_inherent_strain(meas, mode=mode, x0=x0, work_dir=tmp_path / "fit", exe_path=exe,
                                     threads=THREADS)
    print(f"{mode}: truth {truth} recovered {r.params.tolist()} rel {_rel(r.params, truth).max():.2e} "
          f"rms {r.rms_error:.2e} mm, {r.n_evals} evals")
    assert r.success and _rel(r.params, truth).max() <= 1e-5 and r.rms_error < 1e-6
    assert r.n_evals <= max_evals and r.predicted_x is not None
    if mode == "isotropic":
        # legacy scipy least_squares fit
        r2 = am.calibrate_inherent_strain(meas, mode=mode, x0=x0, work_dir=tmp_path / "fit_ls", exe_path=exe,
                                          threads=THREADS, method="least_squares")
        print(f"{mode} least_squares: recovered {r2.params.tolist()} rel {_rel(r2.params, truth).max():.2e}, "
              f"{r2.n_evals} evals")
        assert r2.success and _rel(r2.params, truth).max() < 0.01 and r2.rms_error < 1e-4
        assert len(r2.history) == r2.n_evals


def test_calibrate_orthotropic_twin_cantilevers(tmp_path, exe):
    truth = [-0.005, -0.0025, -0.0015]
    e6 = am.calibrate.params_to_strain(truth, "orthotropic")
    mx = am.simulate_cantilever_profile(e6, am.CantileverSpec(orientation="x"), work_dir=tmp_path / "tx",
                                        exe_path=exe, threads=THREADS)
    my = am.simulate_cantilever_profile(e6, am.CantileverSpec(orientation="y"), work_dir=tmp_path / "ty",
                                        exe_path=exe, threads=THREADS)
    # the x coupon bends with exx, the y coupon with eyy: the two tips differ
    assert abs(mx[1][-1] - my[1][-1]) > 0.05
    r = am.calibrate_inherent_strain(mx, my, mode="orthotropic", x0=[-0.001, -0.001, -0.001],
                                     work_dir=tmp_path / "fit", exe_path=exe, threads=THREADS)
    print(f"orthotropic: truth {truth} recovered {r.params.tolist()} rel {_rel(r.params, truth).max():.2e} "
          f"rms {r.rms_error:.2e} mm, {r.n_evals} evals")
    assert r.success and _rel(r.params, truth).max() <= 1e-5 and r.rms_error < 1e-6 and r.n_evals <= 6
    assert r.predicted_x is not None and r.predicted_y is not None
    np.testing.assert_allclose(r.strain_tensor, e6, rtol=1e-5, atol=1e-12)


def test_cantilever_mesh():
    for o in ("x", "y"):
        m = am.build_cantilever_mesh(am.CantileverSpec(orientation=o))
        a = 0 if o == "x" else 1
        P = m.nodes[m.part_node_mask]
        assert P[:, a].max() == 36.0 and P[:, 2].max() == 8.0 and m.n_support_elems > 0
        assert am.verify_positive_jacobians(m.nodes, m.elements) > 0
        sup_nodes = m.nodes[np.unique(m.elements[m.support_eids - 1]) - 1]
        assert sup_nodes[:, 2].max() == 4.0 and sup_nodes[:, a].min() >= 6.0
        # a tooth under the tip
        assert sup_nodes[:, a].max() == 36.0


# --- 6. displacement transfer + pre-warp compensation -----------------------------------------------------------------

def test_interpolation_reproduces_fields():
    m = am.voxelize_and_mesh(am.make_l_bracket_stl(subdivisions=1), voxel_size=2.0, layer_thickness=2.0)
    rng = np.random.default_rng(3)
    A, b = rng.normal(size=(3, 3)), rng.normal(size=3)
    P = m.nodes
    lin = P @ A.T + b
    quad = np.stack([P[:, 0] * P[:, 2], P[:, 1] ** 2, P[:, 0] * P[:, 1] + P[:, 2] ** 2], axis=1)
    # points inside the part (STL frame = build frame here), on its surface and slightly outside it
    stl = am.make_l_bracket_stl(subdivisions=3)
    q_in = np.concatenate([rng.uniform([0.1, 0.1, 0.1], [7.9, 7.9, 11.9], (200, 3)),
                           rng.uniform([8.1, 0.1, 6.1], [23.9, 7.9, 11.9], (200, 3)), stl.vertices])
    qz = q_in - [0, 0, m.z_shift]
    u, kind = am.interpolate_displacement_to_stl(m, lin, qz, return_kind=True)
    assert (kind == 0).all()
    np.testing.assert_allclose(u, q_in @ A.T + b, atol=1e-10)
    uq = am.interpolate_displacement_to_stl(m, quad, qz)
    Q = q_in
    np.testing.assert_allclose(uq, np.stack([Q[:, 0] * Q[:, 2], Q[:, 1] ** 2, Q[:, 0] * Q[:, 1] + Q[:, 2] ** 2], 1),
                               atol=1e-9)
    q_out = np.array([[24.2, 4.0, 9.0], [-0.1, 3.0, 3.0], [12.0, 8.15, 10.0]])
    u, kind = am.interpolate_displacement_to_stl(m, lin, q_out - [0, 0, m.z_shift], return_kind=True)
    assert (kind == 1).all()
    np.testing.assert_allclose(u, q_out @ A.T + b, atol=1e-10)
    u, kind = am.interpolate_displacement_to_stl(m, lin, np.array([[60.0, 4.0, 6.0]]), return_kind=True)
    assert kind[0] == 2 and np.isfinite(u).all()


def test_compensation_l_bracket(tmp_path, exe):
    target = am.make_l_bracket_stl(subdivisions=2)
    m0 = am.voxelize_and_mesh(target, voxel_size=2.0, layer_thickness=2.0)
    assert m0.n_support_elems > 0
    r = am.compensate_stl(target, "Ti6Al4V", voxel_size=2.0, layer_thickness=2.0, max_iters=3, alpha=1.0,
                          tol_max_err=1e-6, work_dir=tmp_path, exe_path=exe, threads=THREADS)
    for h in r.history:
        print(f"  iter {h['iter']}: max err {h['max_err']:.4e} mm, rms {h['rms_err']:.4e} mm, "
              f"pre-warp {h['max_prewarp']:.4f} mm")
    print(f"compensation: max {r.initial_max_error:.4e} -> {r.final_max_error:.4e} mm, rms {r.initial_rms_error:.4e}"
          f" -> {r.final_rms_error:.4e} mm, reduction {r.error_reduction_pct:.2f} %")
    assert r.initial_max_error > 0.05, "the uncompensated bracket must warp noticeably"
    assert r.error_reduction_pct >= 88.0
    assert r.final_rms_error < 0.1 * r.initial_rms_error
    assert len(r.history) == 4 and r.history[0]["max_prewarp"] == 0.0
    cs = r.compensated_stl
    assert am.is_watertight(cs) and len(cs.vertices) == len(target.vertices)
    assert np.abs(cs.vertices - target.vertices).max() > 0.05
    p = am.write_stl(tmp_path / "comp.stl", cs)
    back = am.read_stl(p)
    assert len(back.vertices) == len(target.vertices) and am.is_watertight(back)
    # Independent fresh-grid round-trip solve on the reloaded pre-warped binary STL
    from scipy.spatial import cKDTree
    m_back = am.voxelize_and_mesh(back, voxel_size=2.0, layer_thickness=2.0)
    di_back = am.generate_am_deck(m_back, tmp_path / "verify_back", "Ti6Al4V", cutoff=True)
    res_back = am.run_fastsolve_am(m_back, di_back, exe_path=exe, threads=THREADS)
    u_back = am.interpolate_displacement_to_stl(m_back, res_back.u_cutoff, back.vertices)
    idx = cKDTree(cs.vertices).query(back.vertices)[1]
    err_back = np.linalg.norm((back.vertices + u_back) - target.vertices[idx], axis=1)
    red_back = 100.0 * (1.0 - float(err_back.max()) / r.initial_max_error)
    print(f"independent reloaded STL round-trip: max err {err_back.max():.4e} mm, reduction {red_back:.2f} %")
    assert red_back >= 85.0


# --- 7. CLI -----------------------------------------------------------------------------------------------------------

def _cli(*args, timeout=300):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), env.get("PYTHONPATH", "")])
    r = subprocess.run([sys.executable, "-m", "fastsolve.am", *map(str, args)], cwd=str(REPO), env=env,
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, f"CLI {args[0]} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r


def test_cli_smoke(tmp_path, exe):
    stl = am.write_stl(tmp_path / "lb.stl", am.make_l_bracket_stl())
    th = ("--threads", str(THREADS))
    r = _cli("slice", stl, "--voxel-size", "2", "--layer-thickness", "2", "--out-dir", tmp_path / "slice")
    d = json.loads((tmp_path / "slice" / "slice.json").read_text())
    assert d["n_layers"] == 6 and d["support_voxels"] == 96 and Path(d["deck"]).is_file()
    assert Path(d["deck"]).with_name("mesh.fsmesh").is_file()
    _cli("slice", stl, "--voxel-size", "2", "--n-layers", "4", "--no-supports", "--out-dir", tmp_path / "slice2")
    assert json.loads((tmp_path / "slice2" / "slice.json").read_text())["support_voxels"] == 0
    _cli("solve", stl, "--material", "Ti6Al4V", "--voxel-size", "2", "--strain=-0.004,-0.003,-0.002",
         "--scan-rotation", "67", "--vtk", tmp_path / "out.vtk", "--json", tmp_path / "out.json",
         "--out-dir", tmp_path / "solve", *th)
    s = json.loads((tmp_path / "out.json").read_text())
    assert s["metrics"]["max_disp_cutoff"] > 0 and (tmp_path / "out.vtk").stat().st_size > 1000
    _cli("solve", stl, "--voxel-size", "2", "--no-cutoff", "--json", tmp_path / "nc.json", "--out-dir", tmp_path / "nc",
         "--steps-per-layer", "2", "--no-vm", *th)
    assert json.loads((tmp_path / "nc.json").read_text())["cutoff_step"] is None
    sx, uz = am.simulate_cantilever_profile((-0.003,) * 3, exe_path=exe, threads=THREADS, work_dir=tmp_path / "cx")
    csv = tmp_path / "meas_x.csv"
    csv.write_text("s,uz\n" + "".join(f"{float(a)!r},{float(b)!r}\n" for a, b in zip(sx, uz)))
    _cli("calibrate", "--mode", "isotropic", "--measured-x", csv, "--material", "Ti6Al4V", "--x0=-0.001",
         "--out-json", tmp_path / "cal.json", "--out-dir", tmp_path / "cal", *th)
    c = json.loads((tmp_path / "cal.json").read_text())
    assert c["params"][0] == pytest.approx(-0.003, rel=0.01)
    _cli("compensate", stl, "--out-stl", tmp_path / "comp.stl", "--material", "Ti6Al4V", "--voxel-size", "2",
         "--max-iters", "1", "--json", tmp_path / "comp.json", "--out-dir", tmp_path / "comp", *th)
    cj = json.loads((tmp_path / "comp.json").read_text())
    assert cj["final_max_error"] < cj["initial_max_error"] and am.is_watertight(am.read_stl(tmp_path / "comp.stl"))
