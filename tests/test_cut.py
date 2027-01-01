"""The section cut (cut.py) against a box whose numbers are known by hand: area, a linear field, and what passes through a cantilever."""
import itertools, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cut, rawout, surface

L, B, H, F = 60.0, 10.0, 20.0, 500.0  # a cantilever along x, held at x = 0, pushed down (-z) by F at x = L


def box(n=(6, 3, 4)):
    """A box of 10-node elements: every cell in six tetrahedra."""
    g = [np.linspace(0, s, 2 * k + 1) for s, k in zip((L, B, H), n)]; X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3); m = [2 * k + 1 for k in n]; at = lambda p: (p[0] * m[1] + p[1]) * m[2] + p[2]; E = []
    for c in itertools.product(*map(range, n)):
        for way in itertools.permutations(range(3)):
            p = [2 * np.array(c)]
            for a in way: p.append(p[-1] + 2 * np.eye(3, dtype=int)[a])
            E.append([at(x) for x in p] + [at((p[i] + p[j]) // 2) for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))])
    return X, np.array(E)


def held():
    X, E = box(); I = B * H ** 3 / 12; x, y, z = X[:, 0], X[:, 1], X[:, 2] - H / 2; S = np.zeros((len(X), 6)); S[:, 0] = F * (L - x) * z / I + 3; S[:, 5] = -F / (B * H)  # bending, a pull of 3 MPa, and the shear spread evenly
    U = np.stack([0 * x, 0 * x, -1e-4 * x ** 2], 1); return {"X": X, "conn": E, "bodies": [("PART", 1, len(E))], "shown": 0, "frames": [{"id": "", "label": "", "six": S, "move": U, "fields": {"stress": 2 * x - y + 3 * z}}]}


@pytest.mark.parametrize("axis, area", [(0, B * H), (1, L * H), (2, L * B)])
@pytest.mark.parametrize("part", [0.31, 0.5, 1.0])  # inside the elements, along their faces, and on the end of the box
def test_the_cut_is_whole_and_a_linear_field_is_exact(axis, area, part):
    at = part * (L, B, H)[axis]; h, A = surface.arrays(cut.block(held(), axis, at)); P = A["positions"]; x, y, z = P.T
    assert h["through"]["area"] == pytest.approx(area, rel=1e-5) and np.allclose(P[:, axis], at)
    assert np.allclose(A["stress"], 2 * x - y + 3 * (z - H / 2), atol=1e-3)
    t = P[A["triangles"]]; assert np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2 == pytest.approx(area, rel=1e-5)


def test_what_passes_through_a_cantilever():
    """Normal force 3 MPa x area, shear F, bending moment F x the distance to the load."""
    for x in (7.0, 30.0, 44.0):
        g = cut.block(held(), 0, x); t = surface.header(g)[0]["through"]
        assert t["force"] == pytest.approx([3 * B * H, 0, -F], abs=0.05) and t["at"] == pytest.approx([x, B / 2, H / 2], abs=1e-3)
        assert t["moment"] == pytest.approx([0, F * (L - x), 0], rel=1e-4, abs=1)


@pytest.mark.parametrize("n", [(1, 0, 0), (1, 1, 0), (2, 1, 1), (3, -1, 2)])
def test_a_slanted_cut_passes_the_same_pull(n):
    """A bar under a plain pull of 3 MPa: the area grows with the slant, the force does not. What is left by rounding is far below the smallest force that is named."""
    V = held(); X, E = V["X"], V["conn"]; S = np.zeros((len(X), 6)); S[:, 0] = 3; n = np.array(n) / np.linalg.norm(n); t = cut.through(X, E, S, cut.plane(X, E, X @ n - (L / 2, B / 2, H / 2) @ n), n)
    assert t["force"] == pytest.approx([3 * B * H, 0, 0], abs=1e-6) and t["area"] == pytest.approx(B * H / n[0], rel=1e-6) and 1e-3 < cut.least(X, E, S) < 0.006 * 3 * B * H


def test_two_bodies_and_the_bent_shape():
    V = held(); n = len(V["conn"]); V["bodies"] = [("PART", 1, n // 2), ("Block", n // 2 + 1, n)]; h, A = surface.arrays(cut.block(V, 1, 4.0)); assert h["bodies"] == ["PART", "Block"] and set(A["body"]) == {0, 1}
    P = surface.arrays(cut.block(V, 2, 10.0, "umag", bend=10.0))[1]["positions"]  # bent 10 times the plane meets the box lower at its free end, so the cut is of the bent shape
    assert np.allclose(P[:, 2], 10.0) and surface.arrays(cut.block(V, 2, 19.0, bend=10.0))[1]["positions"][:, 0].max() == pytest.approx((1 / 1e-3) ** 0.5, rel=0.05)


def test_no_cut_beside_the_part_or_through_a_shell():
    assert surface.header(cut.block(held(), 0, 2 * L))[0]["through"] is None
    with pytest.raises(cut.Hollow): cut.plane(np.zeros((6, 3)), np.arange(6)[None], np.arange(6) - 2.5)


@pytest.mark.parametrize("bend", [0, 1])
def test_where_a_field_has_one_value(bend):
    """What lies above a value ends where a linear field has it: on a plane whose place and size are known, and the surface looks away from the high side."""
    V = held(); V["frames"][0]["fields"]["stress"] = 2 * V["X"][:, 0] + 1; at = 2 * (0.37 * L) + 1; h, A = surface.arrays(cut.block(V, None, at, "stress", bend=bend)); P = A["positions"]
    c = P[A["triangles"].reshape(-1, 3)].astype(float); N = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) / 2
    assert np.allclose(P[:, 0], 0.37 * L, atol=1e-4) and np.allclose(A["stress"], at, atol=1e-4) and -N[:, 0].sum() == pytest.approx(B * H, rel=1e-5) and h["through"] is None
    with pytest.raises(cut.Hollow): cut.block(V, None, 1.0, "worst_case")


@pytest.fixture
def part(tmp_path):
    """A checked part of one element: 100 MPa, yield 250 MPa. solve(stress) writes solver files as a run does, now(file) gives a file the next moment as its time."""
    for d in ("mesh", "fea/fine", "viz", ".mcp"): (tmp_path / d).mkdir(parents=True)
    C = np.array([(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)], float); X = np.vstack([C, [(C[a] + C[b]) / 2 for a, b in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))]]); tick = itertools.count(1)
    def now(f, text): f = tmp_path / f; f.write_text(text); os.utime(f, ns=(t := 1_700_000_000_000_000_000 + next(tick) * 10 ** 9, t))
    def setup(y, f="setup.json", case="lift"): now(f, json.dumps({"analysis": "static", "material": {"name": "m", "E_MPa": 2e5, "nu": 0.3, "yield_MPa": y}, "steps": [{"name": case}], "loads": []}))
    def solve(s):
        now("mesh/part-fine.inp", "*NODE\n" + "".join(f"{i}, {x}, {y}, {z}\n" for i, (x, y, z) in enumerate(X, 1)) + "*ELEMENT, TYPE=C3D10, ELSET=PART\n1, " + ", ".join(map(str, range(1, 11))) + "\n*ELSET, ELSET=PART, GENERATE\n1, 1\n")
        block = lambda n, v: f"  100CL  101 1.0\n -4  {n:<8}    4    1\n" + "".join(f" -1{i:10d}" + "".join(f"{x:12.5E}" for x in v) + "\n" for i in range(1, 11)) + " -3\n"
        now("fea/fine/job.frd", "    1C\n" + block("DISP", [0, 0, 0.01]) + block("STRESS", [0, 0, s, 0, 0, 0]))
    result = lambda n=10: now("results.json", json.dumps({"analysis": "static", "levels": {"fine": {"nodes": n}}}))
    setup(250); solve(100); now("viz/fine.json", "{}"); result(); setup(250, ".mcp/solved-setup.json"); cut._HELD.clear()
    return SimpleNamespace(pd=tmp_path, setup=setup, solve=solve, result=result, top=lambda k: float(cut.volume(tmp_path, "checked")["frames"][0]["fields"][k].max()))


def test_a_checked_part_of_one_body_has_its_name_on_the_cut(part):
    """The engine names the elements only from two bodies on. Without a name the page finds no body for the triangles and hatches the cut instead of colouring it."""
    f = part.pd / "mesh/part-fine.inp"; t = f.stat().st_mtime_ns; f.write_text(f.read_text().split("*ELSET")[0]); os.utime(f, ns=(t, t)); h, A = surface.arrays(cut.block(cut.volume(part.pd, "checked"), 2, 3.0))
    assert h["bodies"] == ["PART"] and set(A["body"]) == {0} and len(A["triangles"]) and np.allclose(A["stress"], 100)


def test_solver_files_of_another_run_are_not_cut(part):
    """A stopped run leaves its solver files beside the last result: no cut, also when the volume was held in memory. Nor back at an older check, whose results.json is written anew, nor with another mesh."""
    assert part.top("stress") == pytest.approx(100)
    part.solve(900)
    with pytest.raises(cut.Hollow): part.top("stress")
    part.result()
    with pytest.raises(cut.Hollow): part.top("stress")


def test_a_mesh_with_other_nodes_is_not_cut(part):
    part.result(11)
    with pytest.raises(cut.Hollow): part.top("stress")


def test_the_cut_uses_the_setup_that_was_solved(part):
    """Yield changed on the page after the check: the safety factor stays that of the result. Without the kept setup there is no cut."""
    part.setup(1000); assert part.top("sf") == pytest.approx(2.5)
    (part.pd / ".mcp" / "solved-setup.json").unlink(); cut._HELD.clear()
    with pytest.raises(cut.Hollow): part.top("sf")
    part.setup(250); part.result(); cut._HELD.clear(); assert part.top("sf") == pytest.approx(2.5)


def test_the_raw_export_keeps_the_solved_case_names(part):
    """A load case renamed on the page after the check: the solver files are still those of the old name. Without the kept setup there is no export."""
    (part.pd / "fea" / "fine" / "job.inp").write_text("*STEP\n"); part.setup(250, case="drop"); out = {p.name: p.read_text(encoding="utf-8") for p in rawout.write(part.pd)}
    assert "lift" in out["cases.csv"] and "[lift]" in out[f"{part.pd.name}.vtu"] and "drop" not in "".join(out.values())
    (part.pd / ".mcp" / "solved-setup.json").unlink()
    with pytest.raises(rawout.NoResult, match="run the analysis again"): rawout.write(part.pd)
