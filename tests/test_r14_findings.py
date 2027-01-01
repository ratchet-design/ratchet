"""Regression test for r14 findings F1, F4, F7, F13, F15: pixi run python tests/test_r14_findings.py.
F7: a console solve waiting for the engine lock is queued, not running (mcp_server.state / console_run).
F13: list_parts names an unconverged mesh when the SF also fails (console.verdict_line; the shared function is in console/server.py).
F1/F4: an inline support region (the console saves {"faces": [6]}) is named in words, never concatenated as a dict, and
results.json is written only after the report is built (engine.rlabel; a crash in the report step leaves no result).
F15: a multi-step run also gets a deflection picture for each other load step, labelled with its step (pics.run)."""
import datetime, json, os, shutil, tempfile
from pathlib import Path
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the app folder
import pics
import mcp_server as M


def ext(v, node, step, xyz=(0, 0, 0)):
    return {"value": v, "node": node, "xyz": list(xyz), "step": step}


def synth(step, umag_max):
    V = [0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 0, 10]  # one tet, hand-worked: corners O X Y Z
    T = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    f = {"umag": [0, .1, .1, umag_max]}
    x = {"umag": {"max": ext(umag_max, 3, step), "min": ext(0.0, 1, step)}}
    return {"tag": "fine" if step == "s2" else f"fine--{step}", "vertices": V, "triangles": T, "face_ids": [1, 2, 3, 4],
            "fields": f, "excluded": [], "step": step, "extremes": x}


def test_step_deflection_pictures():  # governing step s2 (fine-umag) and step s1 (fine--s1-umag, umag only, labelled with its step)
    d = tempfile.mkdtemp(prefix="r14-pics-")
    try:
        os.makedirs(os.path.join(d, "viz"))
        json.dump(synth("s2", 0.3), open(os.path.join(d, "viz", "fine.json"), "w"))
        json.dump(synth("s1", 0.012), open(os.path.join(d, "viz", "fine--s1.json"), "w"))
        done = pics.run(d, "fine")
        assert done[-1] == "fine-s1-umag.png" and "fine-umag.png" in done, done  # no double dash
        assert not [n for n in done if n.startswith("fine-s1-") and n != "fine-s1-umag.png"], done
        for n in done: assert os.path.getsize(os.path.join(d, "pics", n)) > 1000, n
        lab = pics.labels(json.load(open(os.path.join(d, "viz", "fine--s1.json"))), "umag")
        assert "(step s1)" in lab["caption"] and "0.012" in lab["caption"], lab["caption"]  # hand-worked: the step's own max
        print("step_deflection_pictures: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_console_solve_waiting_for_queue_is_queued():  # console solve.out ends in the queue wait: queued; after "our turn": running
    d = Path(tempfile.mkdtemp(prefix="r14-q-"))
    try:
        (d / ".console").mkdir()
        now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        (d / ".console" / "solve.json").write_text(json.dumps({"state": "running", "at": now, "mode": "full", "run": M.console.oskit.process()}))
        (d / ".console" / "solve.out").write_text("[mesh] start\n[queue] waiting for another part's run to finish\n")
        st, det = M.state(d)
        assert st == "queued" and "Ratchet page" in det, (st, det)
        (d / ".console" / "solve.out").write_text("[queue] waiting for another part's run to finish\n[queue] our turn, starting\n[fea] run\n")
        assert M.state(d)[0] == "running"
        (d / ".console" / "solve.out").write_text("[fea] run\n")
        assert M.state(d)[0] == "running"
        print("console_solve_waiting_for_queue_is_queued: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_list_parts_names_unconverged_mesh_with_sf_fail():  # SF 1.2751 of 2 on a mesh that has not settled: both on the list_parts row, and no fail yet
    d = Path(tempfile.mkdtemp(prefix="r14-v-"))
    try:
        (d / "results.json").write_text(json.dumps({"analysis": "static", "pass": False, "converged": False,
            "sf": {"value": 1.2751, "required": 2, "pass": False, "probe": "vm_max", "stress_MPa": 196.1, "yield_MPa": 250},
            "levels": {"fine": {"probes": {}}}}))
        v = M.console.verdict_line(d)
        assert v == "NOT PROVEN (SF 1.28 of 2, mesh not converged)", v
        print("list_parts_names_unconverged_mesh_with_sf_fail: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_engine_inline_region_label_and_results_order():
    from record import rlabel as rl
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine.py"), encoding="utf-8").read()
    assert rl("BORE") == "BORE" and rl({"faces": [6]}) == "Face 6" and rl({"faces": [2, 3], "body": "UPPER"}) == "Faces 2, 3 of UPPER", rl({"faces": [6]})
    assert isinstance(rl({"cylinder": {"axis": "z"}}), str)
    assert 'next((rlabel(b["region"]) for b in SU["bcs"]' in src, "stress_at.support must be a label, not the region dict"
    assert src.index('jwrite(path("results.json"), res)') > src.index('t = record.lines('), "results.json must be written after the report lines"
    print("engine_inline_region_label_and_results_order: PASS")


if __name__ == "__main__":
    fails = []
    for fn in (test_engine_inline_region_label_and_results_order, test_step_deflection_pictures, test_console_solve_waiting_for_queue_is_queued, test_list_parts_names_unconverged_mesh_with_sf_fail):
        try: fn()
        except Exception as e:
            print(f"{fn.__name__}: FAIL {e!r}"); fails.append(fn.__name__)
    print(f"test_r14_findings: {4 - len(fails)} passed, {len(fails)} failed")
    sys.exit(bool(fails))
