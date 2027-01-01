"""Memory-lean AM I/O paths: memory-mapped results, chunked VTK export, compact mesh dtypes and the FSMESH01
compact (flags=7) format. No solver binary needed: solver output is written by a stub."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import fastsolve.am as am  # noqa: E402
from fastsolve.am import runner  # noqa: E402
from fastsolve.am.mesher import GROUP_PART  # noqa: E402


def _lb_mesh(sub=2):
    return am.voxelize_and_mesh(am.make_l_bracket_stl(subdivisions=sub), voxel_size=2.0, layer_thickness=2.0)


def _stub_solver(monkeypatch, n_nodes, n_steps):
    """Replace the fastsolve process by a writer of u.bin / vm.bin (n_steps rows) and summary.json."""
    rng = np.random.default_rng(0)
    U = rng.normal(size=(n_steps, n_nodes, 3))
    VM = rng.uniform(1.0, 2.0, size=(n_steps, n_nodes))

    def run(cmd, cwd=None, **kw):
        d = Path(cwd)
        ws = cmd[cmd.index("--write-steps") + 1] if "--write-steps" in cmd else "all"
        rows = [s - 1 for s in runner.resolve_write_steps(ws, n_steps)]
        U[rows].tofile(d / "u.bin")
        if "--write-vm" in cmd:
            VM[rows].tofile(d / "vm.bin")
        (d / "summary.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runner.subprocess, "run", run)
    return U, VM


def _old_export_vtk(mesh, result, path, step="cutoff", part_only=True):
    """The pre-chunking export_vtk (one big string), kept as the byte-for-byte reference."""
    di = result.deck_info
    s = (di.cutoff_step or di.as_built_step) if step == "cutoff" else di.as_built_step if step == "as_built" \
        else int(step)
    row = result.step_index(s)
    U = result.u[row]
    VM = None if result.vm is None else result.vm[row]
    rows = np.nonzero(mesh.elem_group == GROUP_PART)[0] if part_only else np.arange(mesh.n_elems)
    conn = np.asarray(mesh.elements[rows], dtype=np.int64) - 1
    used, inv = np.unique(conn.ravel(), return_inverse=True)
    conn = inv.reshape(-1, 10)
    P, Uu = mesh.nodes[used], U[used]
    grp = mesh.elem_group[rows]
    lay = mesh.elem_layer[rows]
    o = ["# vtk DataFile Version 3.0\nfastsolve.am step %d\nASCII\nDATASET UNSTRUCTURED_GRID\n" % s,
         f"POINTS {len(P)} double\n"]
    o.append("".join(f"{x:.10g} {y:.10g} {z:.10g}\n" for x, y, z in P))
    o.append(f"CELLS {len(conn)} {11 * len(conn)}\n")
    o.append("".join("10 " + " ".join(map(str, c)) + "\n" for c in conn.tolist()))
    o.append(f"CELL_TYPES {len(conn)}\n" + "24\n" * len(conn))
    o.append(f"CELL_DATA {len(conn)}\nSCALARS group int 1\nLOOKUP_TABLE default\n")
    o.append("".join(f"{g}\n" for g in grp.tolist()))
    o.append("SCALARS layer int 1\nLOOKUP_TABLE default\n" + "".join(f"{k}\n" for k in lay.tolist()))
    o.append(f"POINT_DATA {len(P)}\nVECTORS U double\n")
    o.append("".join(f"{a:.10g} {b:.10g} {c:.10g}\n" for a, b, c in Uu))
    if VM is not None:
        o.append("SCALARS VM double 1\nLOOKUP_TABLE default\n" + "".join(f"{v:.10g}\n" for v in VM[used].tolist()))
    Path(path).write_text("".join(o))
    return Path(path)


@pytest.mark.parametrize("mmap_bytes", [0, 1 << 40], ids=["mmap", "ram"])
def test_results_mmap_and_ram_agree(tmp_path, monkeypatch, mmap_bytes):
    m = _lb_mesh(1)
    di = am.generate_am_deck(m, tmp_path / "d")
    U, VM = _stub_solver(monkeypatch, m.n_nodes, di.n_steps)
    monkeypatch.setattr(runner, "MMAP_MIN_BYTES", mmap_bytes)
    res = am.run_fastsolve_am(m, di, exe_path=sys.executable, write_steps="all")
    assert isinstance(res.u, np.memmap) == (mmap_bytes == 0)
    assert res.u.shape == (di.n_steps, m.n_nodes, 3) and res.vm.shape == (di.n_steps, m.n_nodes)
    np.testing.assert_array_equal(res.u, U)
    np.testing.assert_array_equal(res.vm, VM)
    pm = m.part_node_mask
    assert res.max_disp_cutoff == float(np.linalg.norm(U[di.cutoff_step - 1][pm], axis=1).max())
    assert res.max_vm_as_built == float(VM[di.as_built_step - 1][pm].max())
    for part_only in (True, False):
        a = am.export_vtk(m, res, tmp_path / f"new{part_only}.vtk", part_only=part_only)
        b = _old_export_vtk(m, res, tmp_path / f"old{part_only}.vtk", part_only=part_only)
        assert a.read_bytes() == b.read_bytes()
    # a second solve in the same directory while the first result (and its map) is alive: the old files are
    # released by a garbage collection or the error says why
    del res
    res2 = am.run_fastsolve_am(m, di, exe_path=sys.executable)
    assert res2.written_steps == (di.as_built_step, di.cutoff_step)
    np.testing.assert_array_equal(res2.u[1], U[di.cutoff_step - 1])


def test_compact_mesh_dtypes():
    m = _lb_mesh()
    assert m.elements.dtype == np.int32 and m.elem_layer.dtype == np.int16
    assert m.part_voxel_ijk.dtype == np.int32 and m.part_voxel_elems.dtype == np.int32
    assert m.elements.min() == 1 and m.elements.max() == m.n_nodes
    pe = m.part_voxel_elems.ravel()
    assert np.all(m.elem_group[pe] == GROUP_PART) and np.array_equal(np.sort(pe), np.sort(m.part_eids) - 1)
    s = am.make_l_bracket_stl(subdivisions=2)
    assert s.faces.dtype == np.int32
    assert np.shares_memory(s.with_vertices(s.vertices + 1.0).faces, s.faces)


def _fsmesh_want(m):
    (na, _), (nb, _), (nc, _) = m.support_321
    want = dict(NBOT=m.nbot_nids, NA=[na], NB=[nb], NC=[nc], BASE=m.base_eids, PART=m.part_eids,
                SUPPORTS=m.support_eids)
    for k in range(1, m.n_layers + 1):
        want[f"L{k}"], want[f"S{k}"] = m.layer_eids[k - 1], m.support_layer_eids[k - 1]
    return want


@pytest.mark.parametrize("compact", [False, True], ids=["v1-flags0", "compact-flags7"])
def test_fsmesh_round_trip(tmp_path, compact):
    import struct
    m = _lb_mesh()
    p = am.write_fsmesh(tmp_path / "m.fsmesh", m, compact=compact)
    b = p.read_bytes()
    magic, ver, flags, nn, ne, nns, nes = struct.unpack_from("<8sIIQQII", b, 0)
    assert (magic, ver, nn, ne) == (b"FSMESH01", 1, m.n_nodes, m.n_elems)
    assert flags == (7 if compact else 0)
    n_set_ids = sum(len(np.atleast_1d(v)) for k, v in _fsmesh_want(m).items()
                    if k in ("NBOT", "NA", "NB", "NC", "BASE", "PART", "SUPPORTS") or len(v))
    name_bytes = sum(8 + 4 + len(k) for k, v in _fsmesh_want(m).items()
                     if k in ("NBOT", "NA", "NB", "NC", "BASE", "PART", "SUPPORTS") or len(v))
    iw = 4 if compact else 8
    ids_bytes = 0 if compact else 8 * (m.n_nodes + m.n_elems)
    assert len(b) == 40 + ids_bytes + 24 * m.n_nodes + 10 * iw * m.n_elems + name_bytes + iw * n_set_ids
    if compact:
        # bit1: int32 connectivity right after the float64 xyz (no id arrays, bit0)
        o = 40 + 24 * m.n_nodes
        assert b[o:o + 40 * m.n_elems] == m.elements.astype("<i4").tobytes()
    r = am.read_fsmesh(p)
    assert r["flags"] == flags and r["version"] == 1
    assert np.array_equal(r["node_ids"], np.arange(1, m.n_nodes + 1))
    assert np.array_equal(r["elem_ids"], np.arange(1, m.n_elems + 1))
    assert np.array_equal(r["nodes"], m.nodes) and np.array_equal(r["elements"], m.elements)
    assert r["elements"].dtype == (np.int32 if compact else np.int64)
    want = _fsmesh_want(m)
    for sets in (r["nsets"], r["elsets"]):
        for name, ids in sets.items():
            assert ids.dtype == (np.int32 if compact else np.int64)
            assert np.array_equal(ids, np.asarray(want[name])), name
    assert list(r["nsets"]) == ["NBOT", "NA", "NB", "NC"]


def test_fsmesh_rejects_unknown_flags(tmp_path):
    p = am.write_fsmesh(tmp_path / "m.fsmesh", _lb_mesh(), compact=True)
    b = bytearray(p.read_bytes())
    b[12:16] = (8 | 7).to_bytes(4, "little")
    p.write_bytes(bytes(b))
    with pytest.raises(ValueError, match="flags"):
        am.read_fsmesh(p)


def test_fseig_streamed_layers_and_ids_blocks(tmp_path):
    from fastsolve.am import deck_gen
    m = _lb_mesh()
    ls = deck_gen.resolve_layer_strains((-1e-3, -2e-3, 3e-3), m.n_layers, 67.0)
    steps = deck_gen.layer_fseig_steps(m, ls)
    assert len(steps) == m.n_layers and len(list(steps)) == m.n_layers
    p = deck_gen.write_fseig(tmp_path / "a.fseig", steps)
    q = deck_gen.write_fseig(tmp_path / "b.fseig", [(np.asarray(e), np.tile(ls[k], (len(e), 1)))
                                                    for k, e in enumerate(m.layer_eids)])
    assert p.read_bytes() == q.read_bytes()
    q2 = deck_gen.write_fseig(tmp_path / "c.fseig", iter([steps[k] for k in range(len(steps))]))
    assert q2.read_bytes() == p.read_bytes()
    with pytest.raises(ValueError, match="non-finite"):
        deck_gen.write_fseig(tmp_path / "d.fseig", [(np.array([1]), np.full((1, 6), np.nan))])
    assert not (tmp_path / "d.fseig").exists()
    ids = np.arange(1, 3 * deck_gen._IDS_BLOCK + 7)
    ref = ", ".join(map(str, ids[:12])) + "\n"
    txt = deck_gen._ids(ids)
    assert txt.startswith(ref) and txt == deck_gen._ids(list(ids))
