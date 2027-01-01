"""partfmt: a part written by Ratchet 0.1 (no format number; these are the brief and setup the public 0.1.0 code wrote) opens and keeps its setup,
a copy of setup.json is made before the conversion, and a part of a newer Ratchet is refused in one sentence and left as it is."""
import json, os, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import partfmt

BRIEF = {"part": "old-bar", "title": "Old bar", "material": "A36", "objective": "hold 200 N", "sf_required": 2.0, "analyses": ["modal"], "created": "2026-12-22T03:40:26-06:00", "by": "user"}
SETUP = {"material": {"name": "A36"}, "mesh": {"size_mm": 4}, "regions": {"A": {"plane": {"axis": "x", "at": 0}}}, "bcs": [{"region": "A", "dofs": [1, 2, 3]}]}
pd = Path(tempfile.mkdtemp()) / "old-bar"; pd.mkdir()
(pd / "brief.json").write_text(json.dumps(BRIEF, indent=1), encoding="utf-8")
(pd / "setup.json").write_bytes(raw := json.dumps(SETUP, indent=1).encode())
check("a 0.1 part opens", partfmt.opened(pd) is None)
check("it now says format 2, the rest of the brief kept", partfmt.read(pd / "brief.json") == {**BRIEF, "format": 2})
check("setup.json was copied first", (pd / ".console" / "setup.format1.json").read_bytes() == raw)
check("the setup is unchanged", (pd / "setup.json").read_bytes() == raw)

# 0.1 was closed while a run of the AI went on: its launch() had moved results.json to .mcp/prev-results.json and its engine pics/ to .mcp/prev-pics
os.environ["PARTS_DIR"] = str(pd.parent); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "console"))
import server
for turn in (False, True):
    q = pd.parent / f"cut-{turn}".lower(); m = q / ".mcp"; pics = m / "prev-pics" if turn else q / "pics"; pics.mkdir(parents=True); m.mkdir(exist_ok=True)
    (q / "brief.json").write_text(json.dumps(BRIEF), encoding="utf-8"); (q / "setup.json").write_text(json.dumps({**SETUP, "mesh": {"size_mm": 2}}), encoding="utf-8"); (m / "solved-setup.json").write_bytes(raw)
    (m / "prev-results.json").write_text('{"pass": true}', encoding="utf-8"); (m / "job.json").write_text('{"pid": 0, "started": 1.0}', encoding="utf-8"); (pics / "fine-mises.png").write_bytes(b"old"); (q / "report.md").write_text("old", encoding="utf-8")
    partfmt.opened(q); state = server.mcp_job(q)
    check(f"a result that 0.1 had set aside for a run it did not finish is back ({'running' if turn else 'queued'})", state and state[0] == "failed" and partfmt.read(q / "results.json") == {"pass": True}
          and (q / "pics" / "fine-mises.png").read_bytes() == b"old" and (q / "report.md").read_text(encoding="utf-8") == "old" and (q / "setup.json").read_bytes() == raw, (state, sorted(str(f.relative_to(q)) for f in q.rglob("*"))))

partfmt.STEPS, partfmt.FORMAT = {**partfmt.STEPS, 2: lambda S: {**S, "added": 1}}, 3  # the next format change
check("a later step converts", partfmt.opened(pd) is None and partfmt.read(pd / "setup.json") == {**SETUP, "added": 1})
check("with its own copy", (pd / ".console" / "setup.format2.json").read_bytes() == raw)

for v in (4, "4", 2.5):
    (pd / "brief.json").write_text(json.dumps({**BRIEF, "format": v}), encoding="utf-8"); before = (pd / "brief.json").read_bytes()
    said = partfmt.opened(pd) or ""
    check(f"format {v!r} is a newer Ratchet, and it says so with the next step", said.startswith("This part was made by a newer Ratchet") and said.count(". ") == 1 and said.endswith("."), said)
    check(f"format {v!r}: nothing changed", (pd / "brief.json").read_bytes() == before)
(pd / "brief.json").write_text("{not json", encoding="utf-8")
check("a damaged brief is left to events.damaged", partfmt.opened(pd) is None)
sys.exit(1 if FAIL else 0)
