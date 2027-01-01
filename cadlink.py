"""The console's link to a CAD program (CONTRACT.md, "CAD links"): take the part that is open in SOLIDWORKS or a Part Studio in Onshape into a Ratchet
part, list its dimensions, send a changed one back and get the new geometry. Every step in the CAD program is a tool of the bridges in bridge/ and
bridge-onshape/ (local MCP servers over stdio); this file only calls them. console/server.py hands every request here after its own Host and Origin check.

A change that does not work (a wrong name, a failed rebuild, a STEP that does not build) is set back in the CAD program, and the part keeps its last good
geometry. The page sends a change on release, not while dragging: one takes seconds.

What arrives is one event of the user (events.py), so it is in the history and Undo takes it back. The CAD program does not hear of an Undo: the link
remembers which values each STEP was made with, and the next change sets the CAD program back to them first."""
import hashlib, json, os, queue, re, secrets, shutil, subprocess, threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import events, studio

APP = Path(__file__).resolve().parent
NAMES = {"solidworks": "SOLIDWORKS", "onshape": "Onshape"}
SERVERS = {"solidworks": [str(APP / "bridge" / "server.js")], "onshape": [str(APP / "bridge-onshape" / "server.js")]}  # node's arguments
ROUTE = re.compile(r"/api/parts/([^/]+)/cad(?:/(take|dims))?")
RECORD = ".console/cad-link.json"  # {"cad", "document", "name", "url", "dims", "set": {name: value kept only by the bridge}, "steps": {sha1 of a STEP it gave: {name: value}}, "last": the newest of them}
GEOMETRY = ("inputs/part.step", "cad/part.py", "cad/part.step", "cad/faces.json", "cad/facemap.json", "cad/props.json", "cad/cad.key", "viz/cad.json", ".console/step-export.json")
CALL_S = 330  # the bridges give up after 300 s at the latest and say why
MAX_STEP = 50 * 1024 * 1024
BUSY = "A solve is running for this part. Stop it first."


class LinkError(Exception): """What went wrong, as a sentence for the page."""
class Busy(LinkError): pass


# ---------------------------------------------------------------- the bridges
class Bridge:
    """One running bridge, and the one-time address on this PC it hands its STEP file to."""
    def __init__(self, cad):
        node = shutil.which("node")
        if not node: raise LinkError("The CAD links need Node.js. Start Ratchet with pixi run start, which brings it.")
        self.cad, self.waiting, self.got, self.n = cad, None, None, 0
        me = self

        class Receiver(BaseHTTPRequestHandler):
            def do_PUT(self):
                try: n = int(self.headers.get("Content-Length") or 0)
                except ValueError: n = 0  # not a number: refused as an empty upload
                ok = me.waiting and secrets.compare_digest(self.path, me.waiting) and 0 < n <= MAX_STEP
                if ok: me.waiting, me.got = None, self.rfile.read(n)
                self.send_response(200 if ok else 404); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
            def log_message(self, *a): pass
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Receiver); self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.http.server_address[1]}"
        self.p = subprocess.Popen([node, *SERVERS[cad]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={**os.environ, "FEA_SERVER_URL": self.base},
                                  encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # it ends by itself when this process does: its stdin closes
        self.lines = queue.Queue(); threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for ln in self.p.stdout: self.lines.put(ln)
        self.lines.put(None)

    def alive(self): return self.p.poll() is None

    def close(self):
        try: self.p.kill(); self.p.wait(5)
        except (OSError, subprocess.TimeoutExpired): pass  # it has ended already, or the OS ends it shortly
        self.http.shutdown(); self.http.server_close()

    def tool(self, name, /, **args):
        """One tool's answer as a dict. LinkError carries the bridge's own message."""
        self.n += 1; n = self.n
        try:
            self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": name, "arguments": args}}) + "\n"); self.p.stdin.flush()
            while (ln := self.lines.get(timeout=CALL_S)) is not None:
                m = json.loads(ln)
                if m.get("id") == n: break
            else: raise OSError
        except (OSError, ValueError): self.p.kill(); raise LinkError(f"The {NAMES[self.cad]} link stopped. Try again.") from None
        except queue.Empty: self.p.kill(); raise LinkError(f"{NAMES[self.cad]} did not answer in {CALL_S // 60} minutes. Check it for an open dialog, then try again.") from None
        r = m.get("result")
        if not r: raise LinkError((m.get("error") or {}).get("message") or f"The {NAMES[self.cad]} link gave no answer.")
        text = r["content"][0]["text"]
        if r.get("isError"): raise LinkError(text)
        return json.loads(text)

    def step(self, **args):
        """(the exported STEP, the bridge's answer)"""
        self.got, self.waiting = None, "/" + secrets.token_urlsafe(32)
        try: r = self.tool("export_active_part", put_url=self.base + self.waiting, **args)
        finally: self.waiting = None
        if not self.got: raise LinkError(f"{NAMES[self.cad]} sent no STEP file. Try again.")
        return self.got, r


_BRIDGES, _LOCKS, _L = {}, {}, threading.Lock()  # _L guards the two dicts and _closed, and is held only for a moment
_closed = 0  # how often close_all ran


def lock(*key):
    with _L: return _LOCKS.setdefault(key, threading.Lock())


@contextmanager
def held(cad, part, url=""):
    """One change at a time in the CAD program. SOLIDWORKS has one open part, so everything waits for it. In Onshape only the same part (its bridge answers one
    question at a time) and the same document (another part's change would be in this one's STEP) wait. Always in this order: the part, then the document."""
    if cad != "onshape":
        with lock(cad): yield
        return
    doc = re.search(r"/documents/(?:d/)?(\w+)", url)
    with lock(cad, "part", part), lock(cad, "document", doc[1].lower() if doc else url): yield


def bridge(cad, part):
    """(the running bridge, whether it was just started). Onshape's bridge keeps changed configuration values in memory, so each part has its own;
    SOLIDWORKS has one open part, so one bridge."""
    k = (cad, part if cad == "onshape" else "")
    with lock("start", *k):  # a start can take seconds: only who wants this same bridge waits for it
        with _L:
            old, n = _BRIDGES.get(k), _closed
            if old and old.alive(): return old, False
            _BRIDGES.pop(k, None)
        if old: threading.Thread(target=old.close, daemon=True).start()  # it can take seconds too, and nobody waits for them
        b = Bridge(cad)
        with _L:
            if n == _closed: _BRIDGES[k] = b; return b, True
    b.close()  # close_all ran during the start and could not see this one
    raise LinkError(f"The {NAMES[cad]} link was closed. Try again.")


def close_all():
    global _closed
    with _L: B = [*_BRIDGES.values()]; _BRIDGES.clear(); _closed += 1
    for b in B: b.close()  # without the lock: it can take seconds


# ---------------------------------------------------------------- what the page asks
def links():
    """Each CAD program's state. SOLIDWORKS is asked for its open part. Onshape is not: an account has a limited number of calls a year."""
    sw = {"cad": "solidworks", "name": NAMES["solidworks"], "connected": True, "message": "", "open": None}
    try:
        with held("solidworks", ""): r = bridge("solidworks", "")[0].tool("get_active_part")
        sw["open"] = {"name": r["name"], "document": r.get("path") or r["name"], "volume_mm3": r.get("volume_mm3"), "shape": r.get("shape")}
    except LinkError as ex: sw.update(connected=False, message=str(ex))
    keys = all(os.environ.get(k) for k in ("ONSHAPE_ACCESS_KEY", "ONSHAPE_SECRET_KEY"))
    return [sw, {"cad": "onshape", "name": NAMES["onshape"], "connected": keys, "url": os.environ.get("ONSHAPE_URL", ""),
                 "message": "" if keys else "Onshape is not set up on this PC. bridge-onshape/README.md says how to make API keys; set ONSHAPE_ACCESS_KEY and ONSHAPE_SECRET_KEY, then start Ratchet again."}]


def read(pd):
    """The part's link with the dimensions of the STEP the part has now, or None: a STEP uploaded since then, or CAD the AI wrote, ends it.
    "behind": the values the CAD program does not have, because an Undo changed only the part."""
    try:
        L = json.loads((pd / RECORD).read_text(encoding="utf-8")); at, last = L["steps"][sha(pd / "inputs" / "part.step")], L["steps"][L["last"]]
        L["behind"] = {d["name"]: at[d["name"]] for d in L["dims"] if d["settable"] and d["name"] in at and at[d["name"]] != last.get(d["name"])}
        return {**L, "shape": (L.get("shapes") or {}).get(sha(pd / "inputs" / "part.step")), "dims": [{**d, "value": at.get(d["name"], d["value"])} for d in L["dims"]]}
    except (OSError, ValueError, KeyError, TypeError): return None


def sha(f): return hashlib.sha1(Path(f).read_bytes()).hexdigest()


def shown(L): return L and {"cad": L["cad"], "cad_name": NAMES[L["cad"]], "name": L["name"], "document": L["document"], "url": L["url"], "dims": L["dims"], "behind": L["behind"], "shape": L["shape"]}


def dims_of(r):
    """The bridge's list in the shape of GET /dims, plus settable and the reason when it is not."""
    out = []
    for d in r["dimensions"]:
        why = "calculated from other dimensions" if d.get("driven") else d.get("note", "") if d.get("settable") is False else ""
        if not d.get("shadowed_by_configuration"):  # the bridge changes the configuration parameter of that name
            out.append({"name": d["name"], "label": d["name"], "unit": d["unit"], "value": d["value"], "min": d.get("min"), "max": d.get("max"), "settable": not why, "why": why, "kept": d.get("kind") == "configuration"})
    return out


def where(L): return {"url": L["url"]} if L["cad"] == "onshape" else {"document": L["document"]}


def ready(b, fresh, L):
    """Values a restarted Onshape bridge forgot are set again, before anything is read or exported."""
    if fresh:
        for n, v in L["set"].items(): b.tool("set_dimension", name=n, value=v, **where(L))


def fetch(cad, part, url, old=None):
    """(the STEP of the part open in the CAD program, a new link to it). Call it with the program's lock held."""
    same = old and old["cad"] == cad and cad == "onshape" and old["url"] == url
    L = {"cad": cad, "document": "", "name": "", "url": url if cad == "onshape" else "", "set": old["set"] if same else {}, "steps": {}}
    b, fresh = bridge(cad, part); ready(b, fresh, L)
    if cad == "onshape":
        L["dims"] = dims_of(b.tool("list_dimensions", **where(L))); data, r = b.step(**where(L))
        try: L["name"] = b.tool("get_active_part", **where(L)).get("element") or "Part Studio"
        except LinkError: L["name"] = "Part Studio"
    else:
        data, r = b.step(); L["name"] = r["part"]; L["document"] = r.get("document") or r["part"]
        L["dims"] = dims_of(b.tool("list_dimensions", **where(L)))
    L["shape"] = r.get("shape")
    return data, L


def asked(body):
    """(CAD program, address) of a request that takes a part in."""
    cad = body.get("cad"); url = body.get("url") or ""
    if cad not in SERVERS: raise LinkError("Choose SOLIDWORKS or Onshape.")
    if not isinstance(url, str): raise LinkError("The Onshape address must be text.")
    return cad, url or (os.environ.get("ONSHAPE_URL", "") if cad == "onshape" else "")


def new(con, body):
    """The part open in the CAD program becomes a new part, named after it, as an uploaded STEP file would; the link goes with it. Returns the part."""
    cad, url = asked(body)
    with held(cad, "", url): data, L = fetch(cad, "", url)
    title = re.sub(r"\.sldprt$", "", L["name"], flags=re.I).strip() or "Part"; part = re.sub(r"^-+|-+$", "", re.sub(r"[^a-z0-9]+", "-", title.lower())[:36]); part = part if len(part) > 1 else f"part-{part or 1}"
    for _ in range(3):
        code, r = con.create_part({"part": part, "title": title[:200], "objective": f"Taken in from {NAMES[cad]}."}, [("part_model", "part.step", data)])
        if code != 409: break
        part = con.free_part_id(part)
    if code != 201: raise LinkError(next(iter((r.get("errors") or {}).values()), None) or r.get("error") or f"{NAMES[cad]} sent a file Ratchet cannot use.")
    pd = con.PARTS / part; linked(con, pd, L, data); con.append_log(pd, f"{L['name']} taken in from {NAMES[cad]}", "cad")
    return part


def linked(con, pd, L, data):
    """The link's record: this STEP was made with these values."""
    now = hashlib.sha1(data).hexdigest(); (pd / RECORD).parent.mkdir(exist_ok=True)
    con.wj(pd / RECORD, {k: v for k, v in L.items() if k not in ("behind", "shape")} | {"steps": {**L["steps"], now: {d["name"]: d["value"] for d in L["dims"]}}, "shapes": {**(L.get("shapes") or {}), now: L["shape"]}, "last": now})


def take(con, pd, body):
    """The part open in the CAD program becomes this part's geometry."""
    cad, url = asked(body)
    if not con.can_upload_step(pd): raise Busy("This part's CAD was made by your AI, so the console will not overwrite it.")
    old = read(pd)
    with held(cad, pd.name, url):
        data, L = fetch(cad, pd.name, url, old)
        if old and where(old) == where(L): L.update(steps=old["steps"], shapes=old.get("shapes") or {})
        what = f"{L['name']} taken in from {NAMES[cad]}"; vol = place(con, pd, data, L, what)
    con.append_log(pd, what, "cad")
    return {"link": shown(read(pd)), "volume_mm3": vol}


def change(con, pd, body):
    """New values for dimensions of the linked part: set in the CAD program, exported, built. All of them or none."""
    L, P = read(pd), body.get("params")
    if not L: raise LinkError("This part is not linked to a CAD program. Take it in first.")
    if not isinstance(P, dict) or not P: raise LinkError("Send the dimensions to change as params, a number for each name.")
    known, cad = {d["name"]: d for d in L["dims"]}, NAMES[L["cad"]]
    for n, v in P.items():
        if n not in known: raise LinkError(f"{L['name']} has no dimension named {n}.")
        d = known[n]
        if not d["settable"]: raise LinkError(f"{n} cannot be set: {d['why']}.")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) < 1e9: raise LinkError(f"{n} needs a number.")
    what = f"Changed in {cad}: " + ", ".join(f"{n} {known[n]['value']:g} to {v:g} {known[n]['unit']}".rstrip() for n, v in P.items())
    P = {**L["behind"], **P}; done = []  # [(name, value before)], to set back
    with held(L["cad"], pd.name, L["url"]):
        b, fresh = bridge(L["cad"], pd.name); ready(b, fresh, L)
        try:
            for n, v in P.items():
                r = b.tool("set_dimension", name=n, value=v, **where(L)); done.append((n, r["old"]))
                was = set(r.get("errors_before") or []); new = [e for e in r.get("rebuild_errors") or [] if e not in was]
                if new or (r.get("rebuilt") is False and not was): raise LinkError(f"{cad} could not rebuild {L['name']} with {n} = {v:g} {r['unit']}" + (f": {', '.join(new)}" if new else "") + ".")
                if abs(r["new"] - v) > 1e-6 * max(1, abs(v)): raise LinkError(f"{cad} kept {n} at {r['new']:g} {r['unit']}: something else in the model, such as an equation, sets it.")
            data, r = b.step(**where(L)); L["shape"] = r.get("shape")
            if L["cad"] == "solidworks" or not all(d["settable"] for d in L["dims"]): L["dims"] = dims_of(b.tool("list_dimensions", **where(L)))  # the calculated ones follow
            else: L["dims"] = [{**d, "value": P.get(d["name"], d["value"])} for d in L["dims"]]
            L["set"].update({n: v for n, v in P.items() if known[n]["kept"]}); vol = place(con, pd, data, L, what)
        except Exception as ex:  # whatever went wrong, the CAD program gets its old values back
            stuck = []
            for n, v in reversed(done):
                try: b.tool("set_dimension", name=n, value=v, **where(L))
                except LinkError: stuck.append(f"{n} = {v:g}")
            if not isinstance(ex, LinkError) and not stuck: raise
            raise (type(ex) if isinstance(ex, LinkError) else LinkError)(f"{ex} " + (f"Set {', '.join(stuck)} again in {cad} yourself." if stuck else f"The part keeps its last good shape{f', and {cad} has the old value back' if done else ''}.")) from None
    con.append_log(pd, what, "cad")
    return {"link": shown(read(pd)), "volume_mm3": vol}


def place(con, pd, data, L, what):
    """The STEP becomes the part's geometry and is built (faces, 3D view, volume), as one event named `what`, and link L goes with it. When it does not
    build, every file is put back and there is no event. Returns the volume."""
    cad = NAMES[L["cad"]]
    if bad := con.step_error(data): raise LinkError(f"{cad} sent a file Ratchet cannot use: {bad[1]}.")
    t = con.STEP_JOBS.get(pd.name)
    if t and t.is_alive(): raise Busy("The 3D model of this part is being built. Try again in a moment.")
    was = con.rj(pd / RECORD); linked(con, pd, L, data)  # before the build: the STEP is the new one from its start, and a part read meanwhile is linked too
    try:
        with events.writes(pd, "user", what) as w: vol = build(con, pd, data, cad)  # nobody else writes to the part until it is known to build
    except Exception:
        if was: con.wj(pd / RECORD, was)
        else: (pd / RECORD).unlink(missing_ok=True)
        raise
    if w["event"] and studio.solvable(con, pd): studio.setup_saved(con, pd, w["event"])  # an open live page solves it at once
    return vol


def build(con, pd, data, cad):
    keep, aside = pd / ".console" / "cad-link-keep", con.is_sample(pd)
    shutil.rmtree(keep, ignore_errors=True)
    for f in GEOMETRY:
        if (pd / f).is_file(): (keep / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(pd / f, keep / f)
    try:
        if aside: con.set_aside_sample(pd)
        con.save_step(pd, data); code, rec = con.export_step(pd.name)
        if code != 200: raise Busy(rec["error"])
        con.STEP_JOBS[pd.name].join(); rec = con.step_state(pd) or {}
        if rec.get("state") != "done": raise LinkError(rec["msg"] if "PC was busy" in rec.get("msg", "") or "too long" in rec.get("msg", "") else f"The part from {cad} did not build. Ratchet takes one solid body.")
        return con.rj(pd / "cad" / "props.json", {}).get("volume_mm3")
    except Exception:
        if aside:
            old = pd / ".console" / "sample-run"
            for f in [f for f in old.rglob("*") if f.is_file()]: (pd / f.relative_to(old)).parent.mkdir(parents=True, exist_ok=True); os.replace(f, pd / f.relative_to(old))
        for f in GEOMETRY:
            if (keep / f).is_file(): os.replace(keep / f, pd / f)
            else: (pd / f).unlink(missing_ok=True)
        raise
    finally: shutil.rmtree(keep, ignore_errors=True)


# ---------------------------------------------------------------- the routes
def route(h, method, u, con):
    """Answers the request when it is one of these routes; False leaves it to the console. con: the console's module."""
    if u.path == "/api/cad" and method == "GET": h.send(200, {"links": links()}); return True
    if u.path == "/api/cad/new" and method == "POST":
        if (body := h.json_body()) is None: return True
        try: code, out = 201, {"part": new(con, body)}
        except LinkError as ex: code, out = 422, {"error": str(ex)}
        h.send(code, out); return True
    m = ROUTE.fullmatch(u.path)
    if not m or method not in ("GET", "POST") or (method == "GET") != (m[2] is None): return False
    pd = h.part(m[1])
    if not pd: return True
    if method == "GET": h.send(200, {"link": shown(read(pd))}); return True
    body = h.json_body()
    if body is None: return True
    mine = lock("part", pd.name)
    if not mine.acquire(blocking=False): h.send(409, {"error": "The last change is still on its way. Wait for it, then try again."}); return True
    try:
        if con.job_live(pd): raise Busy(BUSY)
        code, out = 200, (take if m[2] == "take" else change)(con, pd, body)
    except Busy as ex: code, out = 409, {"error": str(ex)}
    except LinkError as ex: code, out = 422, {"error": str(ex)}
    finally: mine.release()  # before the answer: the next change may come right after it
    h.send(code, out)
    return True
