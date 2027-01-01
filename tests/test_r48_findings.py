"""Regression checks for the round-48 e2e findings. Run from the repository folder: pixi run python tests/test_r48_findings.py
F1/F3 the picture's view labels are short (value, plus "hidden in this view" when hidden) and the node / depth below a face is said once, in the title;
F4 reply_to_note's log line quotes the user's note, then the reply; F8 a modal zip's START_HERE describes results.json without a safety factor."""
import json, os, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "console"))
import server as console  # noqa: E402


# F8
names = ["results.json", "pics/fine-umag.png"]
check("F8: a modal results.json is described by its frequencies", "frequencies" in dict(console.zip_contents(names, "modal"))["results.json"]
      and "safety factor" not in dict(console.zip_contents(names, "modal"))["results.json"])
check("F8: a static results.json keeps the safety factor words", "safety factor" in dict(console.zip_contents(names, "static"))["results.json"])
check("F8: no analysis known keeps the old words", dict(console.zip_contents(names))["results.json"] == dict(console.ZIP_ITEMS)["results.json"])

# F4
try:
    pd0 = Path(tempfile.mkdtemp(prefix="r48-"))
    os.environ.setdefault("CONSOLE_DATA", str(pd0))
    import mcp_server as ms
    q = Path(tempfile.mkdtemp(prefix="r48n-")); (q / "notes").mkdir()
    (q / "notes" / "n-001.json").write_text(json.dumps({"id": "n-001", "text": "Please state the peak stress location in the report summary."}))
    ms.mine = lambda part_id: q
    ms.reply_to_note("x", "n-001", "applied", "Peak 144 MPa at the spoke root")
    msgs = [json.loads(l)["msg"] for l in (q / "log.jsonl").read_text().splitlines()]
    check("F4: the log quotes the note, then the reply", any(m.startswith("Agent applied Note n-001: Please state the peak stress location") and m.endswith("| reply: Peak 144 MPa at the spoke root") for m in msgs), msgs)
except ImportError as x:
    print(f"F4: skipped on this host ({x})")

# F1 / F3
try:
    import pics
    V = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]]
    T = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    vz = {"vertices": [c for v in V for c in v], "triangles": [i for t in T for i in t], "tag": "fine", "face_ids": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
          "fields": {"mises": [1.0, 2, 3, 4, 5, 6, 7, 8]}, "excluded": [], "step": "static",
          "extremes": {"mises": {"min": {"value": 1.0, "node": 0, "xyz": V[0]}, "max": {"value": 179.0, "node": 8237, "xyz": [5, 5, 0.3]}}}}
    import matplotlib.pyplot as plt
    seen, real = [], plt.close
    pics.plt.close = lambda fig: seen.append((fig.texts[-1].get_text(), [t.get_text() for ax in fig.axes for t in ax.texts]))
    try:
        pics.render(vz, "mises", os.path.join(tempfile.mkdtemp(prefix="r48p-"), "m.png"), pics.shared(vz))
    finally:
        pics.plt.close = real
    title, texts = seen[0]
    marks = [t for t in texts if t.startswith("max")]
    check("F1: each view label is the value only (plus a hidden note)", marks and all(t.split("\n")[0] == "max 179" for t in marks), texts)
    check("F3: no 'far side' tag in a view label", not any("far side" in t for t in marks), texts)
    check("F1: the caption (under the picture, W4) says where the node lies, once", "0.3 mm below Face 1" in title and title.count("below Face") == 1, title)
except ImportError as x:
    print(f"pics: skipped on this host ({x})")

print("FAILS:", len(FAIL)); sys.exit(1 if FAIL else 0)
