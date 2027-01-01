"""Every example part (console/fixtures, brief "sample": true) agrees with itself: the setup that made its results is saved with it,
the material numbers are the library's for the material the brief names, the stage and status say what files exist, and the report
quotes the same yield and safety factor as results.json. Run: python console/test_examples.py"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ["PARTS_DIR"] = str(HERE / "fixtures")
os.environ["RATCHET_NO_UPDATE_CHECK"] = "1"
import server as srv  # noqa: E402
import materials  # noqa: E402

FIX = HERE / "fixtures"
GATES = ["brief", "concepts", "cad", "cad_review", "setup", "analysis", "optimize", "report", "done"]


def rj(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def examples():
    out = [d for d in sorted(FIX.iterdir()) if d.is_dir() and (rj(d / "brief.json") or {}).get("sample")]
    assert len(out) >= 4, out
    return out


def test_examples():
    for pd in examples():
        brief, st = rj(pd / "brief.json"), rj(pd / "status.json")
        res, setup = rj(pd / "results.json"), rj(pd / "setup.json")
        has_model = (pd / "cad" / "part.step").is_file() and (pd / "cad" / "faces.json").is_file()
        row = srv.summary(pd)
        b = srv.bundle(pd)
        where = pd.name
        assert st["gate"] in GATES, where
        assert row["gate"] == st["gate"] and row["state"] == st["state"], where
        if res is None:
            # an example without results claims no result anywhere: not done, nothing running, one line saying what it ships
            assert st["state"] not in ("done", "running") and st["gate"] in ("brief", "concepts"), (where, st)
            assert not setup and not has_model and not b["report"] and b["results"] is None, where
            assert "no 3D model" in st["msg"] and "results" in st["msg"], (where, st["msg"])
            continue
        # results ship with their own setup and model: the saved setup is the one that produced them
        assert has_model and setup, where
        assert srv.results_mismatch(pd) is None and srv.material_mismatch(pd) is None, where
        assert b["results"] == res and b["setup"] == setup and b["report"], where
        assert not row["needs_rerun"] and not row.get("no_model"), where
        # the setup has a support and a load on faces that exist in the model
        faces = {f["id"] for f in rj(pd / "cad" / "faces.json")}
        assert setup["bcs"] and setup["loads"], where
        for r in setup["regions"].values():
            assert set(r.get("faces", [])) <= faces, (where, r)  # a box region names no faces
        for item in setup["bcs"] + setup["loads"]:
            assert item["region"] in setup["regions"], (where, item)
        # the material numbers are the library's for the material the brief names
        lib = materials.MATERIALS[brief["material"]]
        m = setup["material"]
        assert m["name"] == brief["material"], where
        for k in ("E_MPa", "nu", "yield_MPa", "density_t_mm3"):
            assert m[k] == lib[k], (where, k, m[k], lib[k])
        # the verdict yield, the safety factor and the report text agree
        sf = res["sf"]
        assert sf["yield_MPa"] == m["yield_MPa"], where
        assert abs(sf["value"] - sf["yield_MPa"] / sf["stress_MPa"]) < 0.01, (where, sf)
        assert sf["pass"] == (sf["value"] >= sf["required"]) and sf["required"] == brief["sf_required"] == setup["criteria"]["sf_required"], where
        rep = pd.joinpath("report.md").read_text(encoding="utf-8")
        assert f"{sf['yield_MPa']:g}" in rep and f"{sf['value']:.2f}" in rep and brief["material"] in rep, where
        assert "350" not in rep, where
        # the brief's load is the saved load
        assert "200 N" in brief["load_cases"] and setup["loads"][0]["vector"][2] == -200, where


def test_demo_part_result_is_a_proven_full_check():
    """W2a: demo-part's stored numbers are what a Full check of its saved setup gives (run once with the app's engine: 200 N down on the
    tip of a 20 x 10 x 5 mm 6061-T6 bar fixed at x = 0), and the result is proven: converged on the verdict stress, checked against
    beam theory, with its pictures stored. Hand check: FL^3/(3EI) with I = 10 x 5^3 / 12 = 104.17 mm4 gives -0.0743 mm at the tip."""
    pd = FIX / "demo-part"
    setup, res, rep = rj(pd / "setup.json"), rj(pd / "results.json"), (pd / "report.md").read_text(encoding="utf-8")
    assert setup["loads"][0]["vector"] == [0, 0, -200]
    beam = -200 * 20 ** 3 / (3 * 68900 * (10 * 5 ** 3 / 12))
    chk = res["checks"][0]
    assert chk["probe"] == "tip_uz" and abs(chk["target"] - beam) < 1e-4 and chk["pass"] and abs(chk["err_pct"]) <= chk["tol_pct"], chk
    assert abs(res["levels"]["fine"]["probes"]["tip_uz"] - beam) / abs(beam) < 0.10  # the fine mesh agrees with beam theory within the check's 10 %
    assert res["pass"] is True and res["converged"] is True and res["mesh_checked"] is True, res
    assert res["sf"]["probe"] in setup["convergence"]["probes"] and res["sf"]["convergence_probe"] is True  # the safety factor itself is mesh-checked
    assert max(abs(v) for v in res["change_pct"].values()) <= setup["convergence"]["tol_pct"]
    assert res["levels"]["fine"]["nodes"] > res["levels"]["coarse"]["nodes"] > 1000  # a real two-level mesh, not canned counts
    assert abs(res["sf"]["value"] - 276 / res["sf"]["stress_MPa"]) < 1e-6 and res["sf"]["value"] >= 1.5
    # the stored pictures are the ones the report names, and they exist
    for n in ("fine-sf.png", "fine-mises.png", "fine-umag.png"):
        assert f"![{n[:-4]}](pics/{n})" in rep and (pd / "pics" / n).stat().st_size > 5000, n
    assert (pd / "viz" / "fine.json").is_file() and (pd / "viz" / "coarse.json").is_file()


def test_no_shipped_example_is_out_of_date_waiting_or_paused():
    """W4: an example is finished or a brief only. Its stored result belongs to its current revision, no question is open, nothing waits on the
    user and nothing is paused or running (a part that needs the user is built by the test that needs it, from a copy)."""
    for pd in examples():
        st, res = rj(pd / "status.json"), rj(pd / "results.json")
        b, row = srv.bundle(pd), srv.summary(pd)
        where = pd.name
        assert st["state"] in ("done", "new") and not st.get("waiting_on"), (where, st)
        assert row["open_questions"] == 0 and not [q for q in b["questions"] if q.get("answer") is None], where
        assert not (pd / "questions").is_dir() or all((pd / "answers" / q.name).is_file() for q in (pd / "questions").glob("*.json")), where
        assert not row["needs_rerun"] and not b["setup_stale"] and not b["material_stale"] and b["geom_newer"] is not True and not b["prev_kept"], where
        if res is None:
            assert (st["gate"], st["state"]) == ("brief", "new"), (where, st)
            continue
        # status.js revStale: results are of an earlier revision while the loop is before its Analysis step; a finished part is past it
        assert (st["gate"], st["state"]) == ("done", "done"), (where, st)
        log = [json.loads(x) for x in (pd / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        assert log[-1]["t"] == st["updated"] and [x["t"] for x in log] == sorted(x["t"] for x in log), where
        assert any(x["step"] == "results" for x in log) and b["results_at"] <= st["updated"], where  # the result was written before the part was finished
        assert b["results"]["sf"]["pass"] is True and b["results"]["converged"] is True, where


def test_example_size_block_agrees_with_the_example():
    """R19h (UX-713): a canned optimizer block describes this example: its baseline mass is the mass of the example's own volume and
    material, and its baseline safety factor is the result's."""
    for pd in examples():
        size, res, setup = rj(pd / "optimize" / "size.json"), rj(pd / "results.json"), rj(pd / "setup.json")
        if size is None: continue
        where = pd.name
        assert res and setup, where
        kg = res["volume_mm3"] * setup["material"]["density_t_mm3"] * 1000
        assert abs(size["baseline"]["mass_kg"] - kg) <= 0.05 * kg, (where, size["baseline"]["mass_kg"], kg)
        assert abs(size["baseline"]["margins"]["sf"] - res["sf"]["value"]) <= 0.05 * res["sf"]["value"], where


if __name__ == "__main__":
    test_examples()
    test_demo_part_result_is_a_proven_full_check()
    test_no_shipped_example_is_out_of_date_waiting_or_paused()
    test_example_size_block_agrees_with_the_example()
    print("all example tests passed")
