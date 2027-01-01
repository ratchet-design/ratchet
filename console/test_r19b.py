"""R19b: where a part stands, read by the server. Run: python -m pytest -q console/test_r19b.py"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
TMP = Path(tempfile.mkdtemp(prefix="console-r19b-"))
os.environ["PARTS_DIR"] = str(TMP / "parts")
os.environ["RATCHET_NO_UPDATE_CHECK"] = "1"
(TMP / "parts").mkdir(parents=True)
import server  # noqa: E402
import contract  # noqa: E402


class Alive:  # stands in for the engine's Popen: still running
    def poll(self): return None
    pid = 0


def make(name, out_text=""):
    pd = TMP / "parts" / name; (pd / ".console").mkdir(parents=True)
    (pd / "brief.json").write_text(json.dumps({"title": name, "created": "2026-12-16T09:00:00+00:00"}), encoding="utf-8")
    (pd / ".console" / "solve.json").write_text(json.dumps({"state": "running", "mode": "full", "at": "2026-12-16T10:00:00+00:00"}), encoding="utf-8")
    (pd / ".console" / "solve.out").write_text(out_text, encoding="utf-8")
    server.SOLVES[name] = Alive()
    return pd


def test_tail_text_reads_only_the_end_of_a_big_output():
    f = TMP / "big.out"
    f.write_text("[mesh] old\n" + "x" * 5_000_000 + "\n[fea] newest\n", encoding="utf-8")
    t = server.tail_text(f)
    assert len(t) <= server.TAIL_BYTES and t.rstrip().endswith("[fea] newest")
    assert server.tail_text(TMP / "missing.out") == ""
    with server.read_memo():   # one read per request
        a = server.tail_text(f); f.write_text("changed", encoding="utf-8")
        assert server.tail_text(f) is a


def test_big_solve_output_does_not_slow_the_parts_list():
    pd = make("big", "[queue] x\n" + "noise line 123456789 0123456789\n" * 300_000 + "[fea] [fine] pass 2\n")   # ~9 MB
    server.summary(make("warm", "[mesh] x\n"))   # first call pays the imports
    t = time.time(); row = server.summary(pd); took = time.time() - t
    assert row["state"] == "running" and took < 1.0, took
    assert server.solve_state(pd)["step"] == "fea"   # the newest step is still found


def test_queued_console_solve_on_a_fresh_part_is_at_analysis_not_requirements():
    pd = make("q", f"[queue] [cad]\n{contract.QUEUE_WAIT} for another run\n")
    row = server.summary(pd)
    assert row["state"] == "queued" and row["gate"] == "analysis"
    pd2 = make("r", "[mesh] [coarse] meshing\n")
    row2 = server.summary(pd2)
    assert row2["state"] == "running" and row2["gate"] == "analysis"
    # a part with no run and no gate stays at the Brief
    pd3 = TMP / "parts" / "idle"; pd3.mkdir(); (pd3 / "brief.json").write_text("{}", encoding="utf-8")
    assert server.summary(pd3)["gate"] == "brief"


def test_a_heated_part_is_judged_by_its_hot_strength():  # 7b, task 4: every heat stress check of a steel with a strength by temperature ended in "the stored results are not this setup's"
    make("hot"); pd = TMP / "parts" / "hot"
    m = {"name": "s", "yield_MPa": 435, "by_temperature": [{"T_C": 20, "yield_MPa": 435}, {"T_C": 200, "yield_MPa": 400}]}
    def said(analysis, y, mat=m):
        (pd / "setup.json").write_text(json.dumps({"analysis": analysis, "material": mat}), encoding="utf-8")
        (pd / "results.json").write_text(json.dumps({"sf": {"yield_MPa": y}}), encoding="utf-8"); return server.material_mismatch(pd)
    assert said("thermal_stress", 411.075) is None and said("thermal_stress", 435) is None and said("thermal_stress", 400) is None
    assert "stored results use 250 MPa" in said("thermal_stress", 250) and "stored results use 411.075 MPa" in said("static", 411.075)
    assert "stored results use 411.075 MPa" in said("thermal_stress", 411.075, {"name": "s", "yield_MPa": 435})
    listed = {"name": "4130", "yield_MPa": 435}  # round 8, task 2: picked from the list, the setup holds no rows, the engine still takes the list's
    assert said("thermal_stress", 411.075, listed) is None and "stored results use 90 MPa" in said("thermal_stress", 90, listed) and "stored results use 411.075 MPa" in said("static", 411.075, listed)
