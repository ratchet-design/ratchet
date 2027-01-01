"""The format of a part folder: brief.json "format". A brief without the number was written by Ratchet 0.1 and is format 1. opened(pd) is called
when a part is opened (the console's part routes, mine() of the MCP server, a zip import): it brings an older part to this format a step at a time,
after a copy of setup.json is kept as .console/setup.format<n>.json, and returns one sentence for a part made by a newer Ratchet, which is then
neither changed nor run."""
import json, os, shutil
import oskit

FORMAT = 2
STEPS = {1: lambda setup: setup}  # {n: setup of format n -> n+1}. 1 -> 2 changes nothing: a 0.1 setup is read as it is (tests/test_partfmt.py)


def read(path):
    """A JSON object from a file, else None (missing or damaged: events.damaged speaks for those)."""
    try: o = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError): return None
    return o if isinstance(o, dict) else None


def newer(brief):
    """The sentence for a brief whose format this Ratchet does not read, else None."""
    v = (brief or {}).get("format", 1)
    if type(v) is int and v <= FORMAT: return None
    return f"This part was made by a newer Ratchet (part format {str(v)[:12]}; this one reads up to {FORMAT}). Update Ratchet to open it."


def aside_01(pd):
    """0.1 was closed while a run of the AI went on: the last finished result, which stood aside for it as .mcp/prev-results.json, goes where jobs.aside() looks,
    so the run is closed and the result is put back like that of any run that was cut off (console settle)."""
    m = pd / ".mcp"; old, d, job = m / "prev-results.json", m / "prev", read(m / "job.json")
    if not old.is_file() or (pd / "results.json").exists() or not job or job.get("stopped") or job.get("lost") or (d / "run.json").exists(): return
    d.mkdir(exist_ok=True); shutil.copy2(old, d / "results.json")
    if (pd / "report.md").is_file(): shutil.copy2(pd / "report.md", d / "report.md")
    pics = next((p for p in (m / "prev-pics", pd / "pics") if p.is_dir()), None)  # the engine sets the pictures aside only when the run's turn comes
    if pics: shutil.copytree(pics, d / "pics", dirs_exist_ok=True)
    oskit.save(d / "run.json", json.dumps({"mode": "", "at": None})); os.unlink(old); shutil.rmtree(m / "prev-pics", ignore_errors=True)  # run.json last: from here on it stands aside


def opened(pd):
    b = read(pd / "brief.json")
    if b is None: return None
    if said := newer(b): return said
    v = max(b.get("format", 1), 1)
    if v == FORMAT: return None
    try:
        f = pd / "setup.json"
        if (S := read(f)) is not None:
            keep = pd / ".console" / f"setup.format{v}.json"; keep.parent.mkdir(exist_ok=True)
            if not keep.exists(): oskit.save(keep, f.read_bytes())
            for n in range(v, FORMAT): S = STEPS[n](S)
            if S != read(f): oskit.save(f, json.dumps(S, indent=1))
        if v == 1: aside_01(pd)
        oskit.save(pd / "brief.json", json.dumps({**b, "format": FORMAT}, indent=1))
    except OSError: pass  # a full or locked disk: the part opens as it is, and the next open converts it
