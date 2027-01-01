"""Stage 2A integration: the fastsolve.am tool (Track 5) and the solver features of Tracks 2 and 6 together on one
fastsolve.exe build: a small multi-layer J2 *PLASTIC build (native *INHERENT STRAIN from a FSEIG001 file,
strain-free birth *MODEL CHANGE, ADD, baseplate cut-off) in small strain and NLGEOM, with *MESH BINARY and
--write-steps last2: converges, and the plastic response is distinct from an elastic control.

Run: python -m pytest -q tests/test_am_staging_integration.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import fastsolve.am as am  # noqa: E402

THREADS = 2


# --- Track 2 J2 plasticity + strain-free birth + FSEIG001 + cut-off, on FSMESH01 / --write-steps last2 -----------

PLASTIC_YIELD = 150.0       # MPa, linear hardening to +300 MPa at 2 % plastic strain
ELASTIC_YIELD = 1.0e7       # MPa: never reached, the elastic control of the same (nonlinear) model


def _plastic_build(m, out_dir, nlgeom, yield_stress, exe):
    """fastsolve.am deck (binary mesh, FSEIG001 inherent strain, cut-off) with a J2 *PLASTIC card on the part
    material. In small strain the deck generator writes ADD=WITH STRAIN (an elastic model is linear); the *PLASTIC
    card makes the model nonlinear, so the layers are born strain-free (ADD=STRAIN FREE) there too."""
    di = am.generate_am_deck(m, out_dir, "Ti6Al4V", (-0.004, -0.004, -0.002, 0.0, 0.0, 0.0), nlgeom=nlgeom,
                             cutoff_mode="base_and_supports", binary_mesh=True)
    p = Path(di.deck_path)
    txt = p.read_text()
    card = f"*PLASTIC\n{yield_stress:.10g}, 0.\n{yield_stress + 300.0:.10g}, 0.02\n"
    new, k = re.subn(r"(\*MATERIAL, NAME=MPART\n\*ELASTIC\n[^\n]+\n)", lambda g: g.group(1) + card, txt)
    assert k == 1
    if not nlgeom:
        assert "ADD=WITH STRAIN" in new
        new = new.replace("ADD=WITH STRAIN", "ADD=STRAIN FREE")
    assert "*INHERENT STRAIN, FILE=build.fseig" in new and "*MESH BINARY" in new
    assert ("*STEP, NLGEOM" in new) == nlgeom
    p.write_text(new, newline="\n")
    res = am.run_fastsolve_am(m, di, exe_path=exe, threads=THREADS, compute_vm=True, write_steps="last2")
    assert res.u.shape == (2, m.n_nodes, 3) and res.vm.shape == (2, m.n_nodes)
    assert np.isfinite(res.u).all() and np.isfinite(res.vm).all()
    return di, res


@pytest.mark.parametrize("nlgeom", [False, True], ids=["small", "nlgeom"])
def test_plastic_am_build_binary_last2(tmp_path, exe, nlgeom):
    m = am.voxelize_and_mesh(am.make_l_bracket_stl(), voxel_size=4.0, n_layers=3)
    assert m.n_layers == 3
    di, pl = _plastic_build(m, tmp_path / "plastic", nlgeom, PLASTIC_YIELD, exe)
    _, el = _plastic_build(m, tmp_path / "elastic", nlgeom, ELASTIC_YIELD, exe)
    assert di.n_steps == 4 and di.step_kinds == ["layer:1", "layer:2", "layer:3", "cutoff"]

    pm = m.part_node_mask
    vm_pl, vm_el = pl.vm[0][pm].max(), el.vm[0][pm].max()
    u_pl, u_el = pl.u[1][pm], el.u[1][pm]
    du = float(np.abs(u_pl - u_el).max() / np.abs(u_el).max())
    print(f"plastic build nlgeom={nlgeom}: as-built vm peak {vm_pl:.1f} (plastic) vs {vm_el:.1f} MPa (elastic); "
          f"post cut-off |u| {pl.max_disp_cutoff:.4f} vs {el.max_disp_cutoff:.4f} mm, rel diff {du:.3f}")
    # the elastic control is well above the yield stress, the plastic build's stress is capped near it
    assert vm_el > 1.5 * PLASTIC_YIELD
    assert vm_pl < 0.75 * vm_el
    # yielding changes the residual deformation after the cut-off
    assert du > 0.1
    # both builds keep the plate clamped while building and spring back at the cut-off
    for r in (pl, el):
        assert np.abs(r.u[0][m.nbot_nids - 1]).max() == 0.0
        assert np.abs(r.u[1] - r.u[0])[pm].max() > 1e-4
        for nid, dofs in m.support_321:
            for d in dofs:
                assert abs(r.u[1][nid - 1, d - 1]) < 1e-12
