"""One direction for the print layers: the page's control leaves the layer check (fdm.py, setup.json) and the manufacturing check (dfm.py, brief.json) with the same one,
whoever set one of them before, and Undo takes both back. Run from the app folder: pixi run python tests/test_print_dir.py"""
import json, os, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; TMP = Path(tempfile.mkdtemp(prefix="printdir-")); PARTS = TMP / "parts"; PARTS.mkdir()
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), ENGINE_LOCK=str(TMP / "engine.lock"), RATCHET_NO_UPDATE_CHECK="1", RATCHET_EXTERNAL_SOLVER="off"); os.environ.pop("ENGINE_LOCK_HELD", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import dfm, events, fdm
import server as con

FAIL = []
def ok(name, cond, got=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f": {str(got)[:900]}"), flush=True)
    if not cond: FAIL.append(name)


X, Y, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
SETUP = json.loads((HERE / "examples/beam-tip-force/setup.json").read_text(encoding="utf-8")); LAYERS = {"z_strength_MPa": 30, "sf_required": 1.5}
rj = lambda pd, f: json.loads((pd / f).read_text(encoding="utf-8"))
def part(name, brief, layers):
    pd = PARTS / name; (pd / "cad").mkdir(parents=True); (pd / ".mcp").mkdir(); con.wj(pd / "brief.json", {"part": name, "process_key": "am_fdm", "process": "3D print (FDM)", **brief})
    con.wj(pd / "setup.json", {**SETUP, **({"fdm": {**LAYERS, **layers}} if layers is not None else {})})
    with events.writes(pd, "ai"): pass  # History starts here
    return pd
def both(pd):
    """The direction each of the two checks takes."""
    b, S = rj(pd, "brief.json"), rj(pd, "setup.json"); return [round(float(x), 6) for x in dfm.limits(b, S)["build_dir"]], [round(float(x), 6) for x in fdm.params(S)[0]] if "fdm" in S else None


pd = part("differ", {"dfm": {"build_dir": X, "min_wall_mm": 2}, "dfm_by_check": ["build_dir"]}, {"build_dir": Y})   # check_dfm said X, the setup of the AI says Y
P = con.print_of(pd); ok("two that differ are both shown, with who set the first", (P["build_dir"], P["source"], P["other"]) == (X, "ai", Y) and both(pd) == (X, Y), (P, both(pd)))
for v, why in ((Z, "a third one"), (X, "again another")):
    s, r = con.save_brief("differ", {"build_dir": v}); ok(f"one choice sets both checks: {why}", s == 200 and both(pd) == (v, v) and "other" not in con.print_of(pd), (s, r, both(pd)))
ok("the other rules of the brief stay", rj(pd, "brief.json")["dfm"] == {"min_wall_mm": 2}, rj(pd, "brief.json"))
pd = part("keep-setup", {"dfm": {"build_dir": X}, "dfm_by_check": ["build_dir"]}, {"build_dir": Y}); s, r = con.save_brief("keep-setup", {"build_dir": Y}); ok("the setup's own one counts for both too", s == 200 and both(pd) == (Y, Y), (s, r, both(pd)))
e = events.undo(pd); ok("Undo gives both checks back what they had", both(pd) == (X, Y) and con.print_of(pd)["source"] == "ai", (e, both(pd)))

pd = part("no-direction", {"dfm": {"build_dir": X}}, {}); ok("a layer check without a direction of its own takes Z, and that is told", con.print_of(pd).get("other") == Z, con.print_of(pd))
s, r = con.save_brief("no-direction", {"build_dir": Z}); ok("choosing Z then sets both", s == 200 and both(pd) == (Z, Z) and "other" not in con.print_of(pd), (s, r, both(pd)))

pd = part("on-off", {}, None); ok("nobody chose: Z, and it says so", (con.print_of(pd)["build_dir"], con.print_of(pd)["source"]) == (Z, "default"), con.print_of(pd))
s, r = con.save_brief("on-off", {"build_dir": X}); ok("without a layer check the brief keeps it", s == 200 and both(pd) == (X, None) and con.print_of(pd)["source"] == "brief", (s, r, both(pd)))
s, r = con.save_setup("on-off", {"setup": {**SETUP, "fdm": {**LAYERS, "build_dir": Y}}}); ok("a direction saved with the setup counts for both", s == 200 and both(pd) == (Y, Y), (s, r, both(pd)))
s, r = con.save_setup("on-off", {"setup": SETUP}); ok("the layer check taken out leaves its direction", s == 200 and both(pd) == (Y, None), (s, r, both(pd)))
L = [x["what"] for x in events.lines(pd) if x.get("what")]; ok("History says it in words", L[0] == "Layers stack along +X" and "dfm" not in " ".join(L), L)
for _ in L: events.undo(pd)
ok("Undo of all of it: as at the start", both(pd) == (Z, None) and "dfm" not in rj(pd, "brief.json"), rj(pd, "brief.json"))

con.wj(pd / "dfm.json", {"process": "am_fdm", "pass": True, "violations": [], "limits": {"build_dir": Z, "supports": False}}); ok("a look at how it is made stands while the direction does", con.dfm_of(pd) is not None)
con.save_brief("on-off", {"build_dir": X}); ok("another direction: it has to look again", con.dfm_of(pd) is None)
con.save_brief("on-off", {"build_dir": Z}); con.save_brief("on-off", {"supports": True}); ok("supports allowed: it has to look again", con.dfm_of(pd) is None and dfm.limits(rj(pd, "brief.json"), {})["supports"] is True)
ok("no direction, no change", con.save_brief("on-off", {"build_dir": [0, 0, 0]})[0] == 422 and con.save_brief("on-off", {"build_dir": "x"})[0] == 422 and con.save_brief("on-off", {"supports": 1})[0] == 422)
print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(1 if FAIL else 0)
