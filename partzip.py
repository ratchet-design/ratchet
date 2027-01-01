"""A part from a part zip (what "Download" of a part gives, console server.deliverable) and Duplicate. A zip is from outside, so it gets what an
upload gets and more: a size limit, only the names a part zip holds, no links, STEP files that are STEP files, a setup without formulas, and its
own CAD script (cad/part.py) is set aside as cad/part.py.held, which nothing runs, until the user allows it on the part's page."""
import json, os, re, secrets, shutil, stat, time, zipfile
from pathlib import Path

import contract, filetypes, partfmt, space

MAX_ZIP, MAX_ALL, MAX_FILE, MAX_FILES = 300 * 2**20, 2**30, 200 * 2**20, 5000  # the zip, all of it unpacked, one file, how many
HELD = "cad/part.py.held"
_BAD_NAME = re.compile(r'[\x00-\x1f<>:"|?*\\]|[. ]$|^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$', re.I)  # what Windows cannot store or opens as a device
_LEFT = {".mcp", ".console", "fea", "mesh", "questions", "answers", "notes", "log.jsonl", "events.jsonl"}  # a duplicate starts without the runs, the talk and the log, and so without the user's leave for scripts (cadscript)


class Refused(Exception):
    """The one sentence the user reads."""


def _pattern(p): return "".join(r"(?:[^/]+/)*" if t == "**/" else r"[^/]*" if t == "*" else re.escape(t) for t in re.split(r"(\*\*/|\*)", p)) + r"\Z"


def _members(z, wanted):
    """[(info, path in the part)] of a zip that holds one part folder and nothing a part zip does not hold."""
    allowed = re.compile("|".join(_pattern(p) for p in [*wanted, "START_HERE.txt"]))
    out, tops, seen, total = [], set(), set(), 0
    if len(z.infolist()) > MAX_FILES: raise Refused(f"The zip holds more than {MAX_FILES} files, so it is not a part zip.")
    for i in z.infolist():
        name = i.filename
        said = repr(name[:80])
        kind = stat.S_IFMT(i.external_attr >> 16)
        if kind == stat.S_IFLNK: raise Refused(f"The zip holds a link ({said}), so nothing was imported.")
        if kind not in (0, stat.S_IFREG, stat.S_IFDIR): raise Refused(f"The zip holds something that is not a file ({said}), so nothing was imported.")
        if i.flag_bits & 1: raise Refused("The zip is password protected: unpack it and zip it again without a password.")
        parts = name.rstrip("/").split("/")
        if len(parts) > 8 or len(name) > 200 or any(s in ("", ".", "..") or _BAD_NAME.search(s) for s in parts):
            raise Refused(f"The zip holds a file with a name that is not allowed ({said}), so nothing was imported.")
        if i.is_dir(): continue
        rel = "/".join(parts[1:])
        if not rel or not allowed.match(rel): raise Refused(f"The zip holds {said}, which a part zip does not, so nothing was imported.")
        if rel.lower() in seen: raise Refused(f"The zip holds {said} twice, so nothing was imported.")
        total += i.file_size
        if i.file_size > MAX_FILE or total > MAX_ALL: raise Refused("The zip is too large (200 MB a file, 1 GB in all), so nothing was imported.")
        seen.add(rel.lower()); tops.add(parts[0]); out.append((i, rel))
    if len(tops) != 1 or not any(rel == "brief.json" for _, rel in out): raise Refused("This is not a part zip: it needs one folder with a brief.json. Download on a part's page makes one.")
    return out, tops.pop()


def _check(con, d):
    """The unpacked files, before they become a part."""
    brief = partfmt.read(d / "brief.json")
    if brief is None: raise Refused("The zip's brief.json is damaged, so nothing was imported.")
    if said := partfmt.newer(brief): raise Refused(said)
    for f in d.glob("setup*.json"):
        S = partfmt.read(f)
        if S is None: raise Refused(f"The zip's {f.name} is damaged, so nothing was imported.")
        if contract.formula_string(S) is not None: raise Refused(f"The zip's {f.name} holds a formula (a value starting with '='), which is not allowed, so nothing was imported.")
    for f in [*d.glob("inputs/*"), d / "cad" / "part.step"]:
        if not f.is_file() or f.name == "joints.npz": continue  # the forces of a part split from an assembly (split.py)
        if f.stat().st_size > con.MAX_UPLOAD: raise Refused(f"{f.name} in the zip is larger than 50 MB, so nothing was imported.")
        if bad := con.step_error(f.read_bytes()): raise Refused(f"{f.name} in the zip: {bad[1]}, so nothing was imported.")
    return brief


def _new_id(con, want):
    want = re.sub(r"[^a-z0-9-]+", "-", want.lower()).strip("-")[:41] or "part"
    if len(want) < 2: want = f"part-{want}"
    return want if not (con.PARTS / want).exists() else con.free_part_id(want)


def hold_script(d):
    """Sets a script of the part's own aside (the stand-in of an uploaded part only reads its STEP file and stays). True when it did."""
    f = d / "cad" / "part.py"
    if not f.is_file() or f.read_text(encoding="utf-8", errors="replace").strip() == contract.STEP_STUB.strip(): return False
    os.replace(f, d / HELD)
    return True


def _dated(f, info):
    """The file keeps its time from the zip: whether a result is older than the shape or the setup is read from these times."""
    try: t = min(time.mktime((*info.date_time, 0, 0, -1)), time.time()); os.utime(f, (t, t))
    except (ValueError, OverflowError, OSError): pass


def _copy(a, b, before):
    """Copies one member and returns its size: the bytes that come out are counted, not the size the zip claims, so a zip that lies stops at the limits."""
    n = 0
    while chunk := a.read(1 << 16):
        n += len(chunk)
        if n > MAX_FILE or before + n > MAX_ALL: raise Refused("The zip is too large (200 MB a file, 1 GB in all), so nothing was imported.")
        b.write(chunk)
    return n


def unpack(con, zpath):
    """A part from the zip file at zpath: (status, reply)."""
    con.PARTS.mkdir(parents=True, exist_ok=True)
    d = con.PARTS.parent / f".import-{secrets.token_hex(6)}"
    try:
        try:
            with zipfile.ZipFile(zpath) as z:
                members, top = _members(z, con.DELIVER)
                if said := space.short(d, sum(i.file_size for i, _ in members)): raise Refused(said)
                total = 0
                for info, rel in members:
                    if rel == "START_HERE.txt": continue
                    if (m := re.fullmatch(rf"export/{re.escape(top)}((?:-drawing)?\.\w+)", rel)):
                        if any(r.lower() == f"export/part{m[1]}".lower() for _, r in members): continue  # as _members compares names: Windows takes PART.step and part.step for one file
                        rel = f"export/part{m[1]}"  # named after the part for a shop (server.shop_names)
                    f = d / rel; f.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as a, open(f, "xb") as b: total += _copy(a, b, total)
                    _dated(f, info)
        except (zipfile.BadZipFile, NotImplementedError, EOFError, UnicodeError):
            raise Refused("This file is not a zip that can be read, so nothing was imported.")
        except FileExistsError:
            raise Refused("The zip holds one file twice under names that differ only in capitals, so nothing was imported.")
        brief = _check(con, d)
        step, exported = d / "cad" / "part.step", d / "export" / "part.step"
        if not step.is_file() and exported.is_file(): step.parent.mkdir(exist_ok=True); shutil.copyfile(exported, step)  # the zip stores one of two equal STEP files once
        held = hold_script(d)
        with con.LOCK:
            part = _new_id(con, top)
            con.wj(d / "brief.json", {**brief, "part": part, "imported": con.now()})
            os.rename(d, con.PARTS / part)
        partfmt.opened(con.PARTS / part)  # an older zip is converted as an older part is
        con.append_log(con.PARTS / part, "Imported from a zip" + (": its CAD script is not run until you allow it" if held else ""), "console")
        if (con.PARTS / part / "cad" / "part.step").is_file() or (con.PARTS / part / "cad" / "part.py").is_file(): con.export_step(part, held=True)  # its faces and 3D view, as after an upload: from the STEP file, never by the script that waits
        return 201, {"part": part, "script_held": held}
    except Refused as ex: return 422, {"error": str(ex)}
    finally: shutil.rmtree(d, ignore_errors=True)


OLD_SHAPE = ("results.json", "report.md", "viz", "pics", "analyses", "export", "optimize", "dfm.json", "recon.json", "handcalc.json", "drawing", "cad/part.py", "cad/params.json", HELD)  # what tells of the shape a new one replaces


def like(con, pd, data, filename, title):
    """A new part from a CAD file that starts with the setup of `pd`. The faces of the old shape come along, so the engine finds them again on the new one, as it does when a shape is replaced."""
    data, no = filetypes.as_step(data, filename)
    if no: return 400, {"error": no}
    if bad := con.step_error(data): return bad[0], {"error": bad[1][0].upper() + bad[1][1:] + "."}
    title = title.strip()[:80] or Path(filename).stem or pd.name
    code, r = duplicate(con, pd, title)
    if code != 201: return code, r
    d = con.PARTS / r["part"]
    for n in OLD_SHAPE: shutil.rmtree(d / n) if (d / n).is_dir() else (d / n).unlink(missing_ok=True)
    con.save_step(d, data)  # first: a setup on the sample bar would be set aside by the upload, and here it is what was asked for
    c, said = con.upload_step(d.name, data, "", filename)
    if c != 200: shutil.rmtree(d, ignore_errors=True); return c, said
    return code, r


def duplicate(con, pd, title=""):
    """A copy of the part under a new id: its files and results, without its runs, questions, notes and log. title: the name of the new part, when it is not to be called a copy."""
    if con.job_live(pd): return 409, {"error": "A run is going on this part: duplicate it when the run has ended."}
    with con.LOCK:
        part = _new_id(con, title or f"{pd.name[:36]}-copy")
        d = con.PARTS / part
        try:
            shutil.copytree(pd, d, ignore=lambda at, names: [n for n in names if Path(at) == pd and n in _LEFT or os.path.islink(os.path.join(at, n)) or n.endswith(".tmp")])
        except (OSError, shutil.Error):
            shutil.rmtree(d, ignore_errors=True); raise
        brief = partfmt.read(d / "brief.json") or {"part": part}
        con.wj(d / "brief.json", {**brief, "part": part, "title": con.free_title(title) if title else f"{brief.get('title') or pd.name} (copy)"[:80], "created": con.now()})
        for n in ("setup-ui.json", "setup-kept.json"):
            if (pd / ".console" / n).is_file(): (d / ".console").mkdir(exist_ok=True); shutil.copy2(pd / ".console" / n, d / ".console" / n)
    con.append_log(d, f"Duplicated from {pd.name}", "console")
    return 201, {"part": part}


def allow_script(con, pd):
    """The user's click: the CAD script a zip brought becomes the part's script."""
    held, f = pd / HELD, pd / "cad" / "part.py"
    if not held.is_file(): return 409, {"error": "This part has no script waiting."}
    if con.job_live(pd): return 409, {"error": "A run is going on this part: allow the script when the run has ended."}
    if f.is_file() and f.read_text(encoding="utf-8", errors="replace").strip() != contract.STEP_STUB.strip():
        return 409, {"error": "The part has another CAD script now, so the one from the zip is not put over it."}
    os.replace(held, f)
    con.append_log(pd, "You allowed the CAD script that came with the zip", "console")
    return 200, {"ok": True}
