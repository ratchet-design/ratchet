"""The console's routes for the small things a released app needs (CONTRACT.md "App care"). route() is asked before every other route:
True when it has answered. `con` is the console server's module."""
import re, shutil, tempfile
from urllib.parse import parse_qs

import about, contract, partfmt, partzip, settings, space, split


def route(h, method, u, con):
    path = u.path
    if path == "/api/running" and method == "GET": h.send(200, {"runs": [pd.name for pd in con.part_dirs() if con.job_live(pd)]}); return True
    if path == "/api/about" and method == "GET": h.send(200, about.about()); return True
    if path == "/api/problem-report" and method == "GET": h.send(200, {"text": about.report(con.PARTS), "note": "Nothing is sent anywhere. Read it, then copy it into your report."}); return True
    if path == "/api/settings":
        if method == "GET": h.send(200, settings.view()); return True
        if method == "POST":
            if (body := h.json_body()) is not None:
                try: settings.save(body)
                except ValueError as ex: h.send(400, {"error": str(ex)}); return True
                except OSError as ex: h.send(*(507, {"error": space.FULL}) if space.full(ex) else (500, {"error": "The settings could not be written."})); return True
                h.send(200, settings.view())
            return True
    if path == "/api/import" and method == "POST":  # the raw bytes of a part zip
        if (n := h.body_length()) is None: return True
        if not 0 < n <= partzip.MAX_ZIP:
            h.send(413, {"error": "Choose a part zip of 300 MB or less."}); return True
        with tempfile.TemporaryFile() as f:  # never whole in memory
            while n > 0 and (b := h.rfile.read(min(n, 1 << 20))): f.write(b); n -= len(b)
            f.seek(0); h.send(*partzip.unpack(con, f))
        return True
    if method == "POST" and (m := re.fullmatch(r"/api/parts/([^/]+)/(duplicate|split|allow-script)", path)):
        if not (pd := h.part(m.group(1))) or (body := h.json_body()) is None: return True
        if said := partfmt.opened(pd): h.send(409, {"error": said})
        elif m.group(2) == "duplicate": h.send(*partzip.duplicate(con, pd))
        elif m.group(2) == "split":
            if not isinstance(b := body.get("bodies") or [], list) or not all(isinstance(x, str) for x in b): h.send(400, {"error": "bodies is a list of part names."})
            else: h.send(*split.apart(con, pd, b))
        elif not __import__("studio").clicked(h, pd, body): h.send(403, {"error": "Only a click on the part's open page counts."})  # as pause and lock: the page's key, not only its Origin
        else: h.send(*partzip.allow_script(con, pd))
        return True
    if method == "POST" and (m := re.fullmatch(r"/api/parts/([^/]+)/like", path)):  # the raw bytes of a CAD file: a new part of that shape with the setup of this one
        if not (pd := h.part(m.group(1))) or (n := h.body_length()) is None: return True
        if not 0 < n <= con.MAX_UPLOAD: h.send(413, {"error": "Choose a STEP or IGES file of 50 MB or less."}); return True
        q, data = parse_qs(u.query), h.rfile.read(n)
        if said := partfmt.opened(pd): h.send(409, {"error": said})
        else: h.send(*partzip.like(con, pd, data, q.get("name", [""])[0], q.get("title", [""])[0]))
        return True
    if path == "/api/space" and method == "GET":
        h.send(200, {**shutil.disk_usage(con.PARTS if con.PARTS.is_dir() else contract.data_home().parent)._asdict(), "parts": [space.of_part(pd) for pd in con.part_dirs()]}); return True
    if method == "POST" and (m := re.fullmatch(r"/api/parts/([^/]+)/free-space", path)):
        if (pd := h.part(m.group(1))) and h.json_body() is not None: h.send(*space.free(con, pd))
        return True
    if method == "POST" and (m := re.fullmatch(r"/api/parts/([^/]+)/solve", path)) and (pd := con.PARTS / m.group(1)).is_dir():
        if said := space.before_run(pd):
            h.json_body(); h.send(507, {"error": said}); return True
    if (m := re.match(r"/api/parts/([^/]+)", path)) and con.PART_RE.match(m.group(1)) and (con.PARTS / m.group(1)).is_dir():
        if (said := partfmt.opened(con.PARTS / m.group(1))) and method != "GET":  # a part of a newer Ratchet: read, never changed or run
            h.send(409, {"error": said}); return True
