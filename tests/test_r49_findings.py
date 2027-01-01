"""Regression checks for the round-49 e2e findings. Run from the repository folder: pixi run python tests/test_r49_findings.py
F4 a CAD cylinder face carries its axis point and arc, and a hole split in two halves is named as one hole; F7 a face's area is the
precise (adaptive) integral; F8 the frame result line is labelled and rounded; F11 inspect_part(body) logs the mating part's own faces."""
import asyncio, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "console"))
import server as console  # noqa: E402



def faces_of(step_writer):
    d = Path(tempfile.mkdtemp(prefix="r49f-")); (d / "inputs").mkdir(); (d / "cad").mkdir()
    step_writer(str(d / "inputs" / "part.step"))
    (d / "cad" / "part.py").write_text(console.STEP_STUB); (d / "brief.json").write_text('{"part": "x"}')
    r = subprocess.run([sys.executable, str(HERE / "engine.py"), str(d), "faces"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    return d, json.loads((d / "cad" / "faces.json").read_text())


try:
    from build123d import Box, Cylinder, Pos, export_step
    # a 40 x 20 x 10 block with a dia-8 hole whose axis (z) lies on the block's +Y face: the hole is a 180 deg half cylinder
    def notch(p):
        export_step(Box(40, 20, 10) - Pos(0, 10, 0) * Cylinder(4, 10), p)
    d, F = faces_of(notch)
    cyl = [f for f in F if f["type"] == "Cylinder"]
    check("F4: the half hole is one cylinder face", len(cyl) == 1, [f["type"] for f in F])
    c = cyl[0] if cyl else {}
    check("F4: its centroid is off the axis (2r/pi)", abs(abs(c.get("centroid", [0, 0])[1] - 10) - 8 / 3.141592653589793) < 0.02, c.get("centroid"))
    check("F4: axis_point is on the axis (x 0, y 10)", c.get("axis_point") and abs(c["axis_point"][0]) < 1e-3 and abs(c["axis_point"][1] - 10) < 1e-3, c.get("axis_point"))
    check("F4: axis_dir is z", c.get("axis_dir") and abs(abs(c["axis_dir"][2]) - 1) < 1e-6, c.get("axis_dir"))
    check("F4: the face spans 180 deg", abs((c.get("sweep_deg") or 0) - 180) < 0.5, c.get("sweep_deg"))
    # the two caps of a constant-section block have the same area
    caps = sorted((f for f in F if f["type"] == "Plane" and f["normal"] and abs(abs(f["normal"][2]) - 1) < 1e-6), key=lambda f: f["centroid"][2])
    check("F7: the two z caps have equal areas", len(caps) == 2 and abs(caps[0]["area_mm2"] / caps[1]["area_mm2"] - 1) < 1e-6, [f["area_mm2"] for f in caps])
    shutil.rmtree(d, ignore_errors=True)
except ImportError as x:
    print(f"F4/F7: skipped on this host ({x})")

try:
    pd0 = Path(tempfile.mkdtemp(prefix="r49-")); os.environ.setdefault("CONSOLE_DATA", str(pd0))
    import mcp_server as ms
    # two halves of one hole (same axis, same radius) are named as one hole; a lone partial cylinder says so
    fs = [{"id": 11, "radius": 4.05, "axis_point": [10.3, 0.0, -37.5], "axis_dir": [-1.0, 0.0, 0.0], "sweep_deg": 180.0},
          {"id": 135, "radius": 4.05, "axis_point": [10.3, 0.0, -37.5], "axis_dir": [1.0, 0.0, 0.0], "sweep_deg": 180.0},
          {"id": 12, "radius": 4.05, "axis_point": [10.3, -32.476, -18.75], "axis_dir": [-1.0, 0.0, 0.0], "sweep_deg": 90.0}]
    h = ms.split_holes(fs)
    check("F4: split halves pair up", h.get(11) == [135] and h.get(135) == [11] and 12 not in h, h)
    w11, w12 = ms.cyl_words(fs[0], h), ms.cyl_words(fs[2], h)
    check("F4: inspect line gives the axis and names the other half", "axis through [10.3, 0.0, -37.5]" in w11 and "one hole with face 135" in w11, w11)
    check("F4: a lone partial cylinder says so", "90 deg arc (a partial cylinder)" in w12, w12)
    check("F4: a face without an axis adds nothing", ms.cyl_words({"id": 1}, h) == "")

    # inspect_part(body=...) logs the mating part's own face count and its gap to the part, once per uploaded file
    from build123d import Box, Pos, export_step
    q = Path(tempfile.mkdtemp(prefix="r49m-")); (q / "inputs").mkdir(); (q / "cad").mkdir(); (q / ".mcp").mkdir()
    export_step(Box(10, 10, 10), str(q / "inputs" / "part.step")); export_step(Pos(20, 0, 0) * Box(10, 10, 10), str(q / "inputs" / "SHAFT.step"))
    (q / "cad" / "props.json").write_text(json.dumps({"solids": 1, "volume_mm3": 1000, "bbox": [[-5, -5, -5], [5, 5, 5]]}))
    ms.mine = lambda part_id: q
    asyncio.run(ms.inspect_part("x", body="SHAFT")); asyncio.run(ms.inspect_part("x", body="SHAFT"))
    msgs = [json.loads(l)["msg"] for l in (q / "log.jsonl").read_text().splitlines()] if (q / "log.jsonl").exists() else []
    ml = [m for m in msgs if m.startswith("Mating part SHAFT")]
    check("F11: one log line for the mating part, with its faces and gap", len(ml) == 1 and "6 CAD faces listed" in ml[0] and "10 mm apart" in ml[0], msgs)
except ImportError as x:
    print(f"F11: skipped on this host ({x})")

# the frame result line is labelled and rounded
d = tempfile.mkdtemp(prefix="r49fr-")
shutil.copyfile(HERE / "parts" / "frame-cantilever" / "setup.json", os.path.join(d, "setup.json"))
subprocess.run([sys.executable, str(HERE / "frame.py"), d], capture_output=True, text=True)
lines = [json.loads(l)["msg"] for l in open(os.path.join(d, "log.jsonl"))] if os.path.exists(os.path.join(d, "log.jsonl")) else []
res = [m for m in lines if m.startswith(("PASS:", "FAIL:"))]
check("F8: labelled frame result line", len(res) == 1 and "yield SF" in res[0] and "whole frame" in res[0] and "weakest member" in res[0], lines[-3:])
import re
check("F8: numbers have at most 3 significant figures", res and not re.search(r"\d\.\d{3,}", res[0]), res)

print("test_r49_findings:", "OK" if not FAIL else f"{len(FAIL)} FAIL"); sys.exit(1 if FAIL else 0)
