"""One interface to the programs that mesh a body: same shape and sizes in, same kind of mesh out (CONTRACT.md, "Meshers").
Gmsh is always there (engine.meshgmsh). An external mesher is a separate program found through a manifest. It stays alive for as long as this
process does and gets one job after the other. A shape it refuses, a crash, a hang or a mesh that fails a check raises
Failed with the reason, and engine.meshbody meshes that body with Gmsh."""
import json, os, queue, socket, struct, subprocess, threading, time
import numpy as np
import arrays, oskit, solvers

FORMAT = 1  # of the manifest and of a job
LIMIT_S, START_S = {"preview": 30, "refined": 30, None: 300}, 60  # seconds one job may take, by level; added for the first job of a process, which still loads
NONE, OFF = "no external mesher is installed", "the external mesher is switched off"  # the two reasons for Gmsh that a run does not log
CCX_ORDER = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]  # tet10 nodes in the order of C3D10 -> in Gmsh's order (and back)


class Failed(Exception):
    """This body has no mesh from the external mesher; the text says why in one sentence."""


class Unusable(Failed):
    """The program answered and there is no usable mesh of this file: another file of the same shape may do."""


class External:
    def __init__(self, man, folder):
        self.name, self.version = str(man["name"])[:60], str(man.get("version") or "")[:40]
        self.program, self.args = os.path.abspath(folder / man["program"]), [str(a) for a in man.get("args") or []]  # an absolute program stays as it is
        self.title = f"{self.name} {self.version}".strip()


def external():
    """(the installed external mesher, None) or (None, why there is none)."""
    return solvers.installed("mesher", "RATCHET_EXTERNAL_MESHER", "external-mesher.json", FORMAT, NONE, OFF, External)


def info(bodies):
    """The `mesher` block of level.json and results.json. bodies: {body name: (External or None for Gmsh, why)} of one level."""
    ext, gm = next((m for m, _ in bodies.values() if m), None), {b: why for b, (m, why) in bodies.items() if not m}
    if ext and not gm: return {"ran": "external", "name": ext.name, "version": ext.version or None, "why": f"{ext.title} is installed and meshed every body"}
    why = next(iter(gm.values())) if len(set(gm.values())) == 1 else "; ".join(f"{b}: {w}" for b, w in gm.items())
    if not ext: return {"ran": "gmsh", "name": "Gmsh", "version": None, "why": why}
    return {"ran": "mixed", "name": f"{ext.name} and Gmsh", "version": ext.version or None, "why": f"Gmsh meshed {', '.join(gm)}: {why}"}


# --- the program, kept alive -------------------------------------------------------------------------------------------------------
_LOCK = threading.RLock()  # one job at a time: the two levels of a run take turns, and the program uses the processor's cores by itself
_S = {"p": None, "cmd": None, "said": None, "fresh": True, "lent": None}  # the process, its command, the lines it said, no answer from it yet; the line to the live worker's program, when this process uses that one
_PAUSE = {"bad": 0, "until": 0.0, "why": None}  # crashes and hangs in a row; until when it is not asked, and why


def start(m):
    """The program runs after this call. An engine run calls it early, so that loading overlaps the CAD work. Raises Failed."""
    with _LOCK:
        if time.monotonic() < _PAUSE["until"]: raise Failed(_PAUSE["why"])
        if _S["lent"] or _borrow(m): return
        cmd, p = [m.program, *m.args, "--serve"], _S["p"]
        if p is not None and _S["cmd"] == cmd and p.poll() is None: return
        stop()
        try: p, said = solvers.resident(cmd, "mesher.log", _behind, **oskit.new_group())
        except OSError as ex: raise _bad(f"{m.name} could not be started: {ex.strerror or ex}")
        _S.update(p=p, cmd=cmd, said=said, fresh=True)


def stop():
    """Ends the program, also in the middle of a job. The next job starts it again."""
    p, c = _S["p"], _S["lent"]; _S["p"] = _S["lent"] = None  # without the lock: a run that is stopped does not wait for the job
    if c is not None: c.close()  # the live worker ends the job that this process does not wait for any more
    if p is not None and p.poll() is None: oskit.kill_tree(p.pid)


def _bad(why):  # a crash or a hang: the second one in a row ends the use for ten minutes
    _PAUSE["bad"] += 1
    if _PAUSE["bad"] > 1: _PAUSE.update(bad=0, until=time.monotonic() + 600, why=why)
    return Failed(why)


def _ended(m, p):  # its process p is gone, or its output is closed
    try: code = p.wait(5)  # before stop(): on Linux the one who ends a process takes its exit code
    except subprocess.TimeoutExpired: code = None
    stop()
    return _bad(f"{m.name} " + ("stopped answering in the middle of the job" if code is None else f"crashed (code {hex(code) if code > 0 else code})" if code and (code < 0 or code >= 0xC0000000) else f"ended in the middle of the job (exit code {code})") + ", see mesher.log in the data folder")


def _behind(line):  # how many bytes of a mesh file follow this answer
    try: return max(int(json.loads(line).get("mesh_bytes") or 0), 0)
    except (ValueError, TypeError, AttributeError): return 0


def _ask(m, job, cad, limit, tick):
    """(the answer of the program to one job, the mesh file). cad: the bytes of the CAD file. tick() is called while it works and may raise to give the job up."""
    start(m)
    if c := _S["lent"]:
        try: return _ask_lender(c, job, cad, limit, tick)
        except (EOFError, OSError): _give_up(); start(m)  # the live worker ended: a program of its own, as without one
    p, said = _S["p"], _S["said"]
    if p is None: raise Failed(f"{m.name} was stopped")
    solvers.send(p, {**job, "step_bytes": len(cad)}, cad)
    end = time.monotonic() + limit + (START_S if _S["fresh"] else 0)

    def get():
        while True:
            try: got = said.get(timeout=0.5); break
            except queue.Empty:
                try: tick()
                except BaseException: stop(); raise
                if time.monotonic() > end: stop(); raise _bad(f"{m.name} did not finish within {limit:g} s and was stopped")
        if got is None: raise _ended(m, p)
        return got

    line = get(); data = get() if _behind(line) else b""; _S["fresh"] = False
    try: a = json.loads(line); code, why = int(a["code"]), str(a.get("reason") or "")[:300]
    except (ValueError, KeyError, TypeError): stop(); raise _bad(f"the answer of {m.name} cannot be read")
    _PAUSE["bad"] = 0; tail = f": {why}" if why else ""
    if code == 3: raise Unusable(f"{m.name} refused this shape{tail}")
    if code: raise Unusable(f"{m.name} failed (code {code}){tail}")
    return a, data


# --- the live worker's program, lent to a check --------------------------------------------------------------------------------------
# The live worker (live.py) has the program loaded, and starting another one costs a check 1.5 s and its memory a second time. So the worker takes the jobs of a check too:
# RATCHET_MESHER, "port:key", says where it listens on this computer. Without it, or when it has another program or ends, the check starts its own.
_LENT = {"at": None, "on": False}  # when the last lent job ended (inf while one runs); this process lends, so it never borrows (from itself)


def _at_once(c):
    """A connection of multiprocessing that sends every message at once. Without it a short message waits until the last one is confirmed, and the other side confirms after 40 ms (Linux) to 200 ms (Windows):
    each job lost that much, and so did the handshake."""
    s = socket.socket(fileno=c.fileno())
    try: s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    finally: s.detach()
    return c


def lend():
    """In the live worker: takes the jobs of checks from now on. Returns what RATCHET_MESHER is for them."""
    from multiprocessing import AuthenticationError
    from multiprocessing.connection import Listener, answer_challenge, deliver_challenge
    key = os.urandom(16); ls = Listener(("127.0.0.1", 0)); _LENT["on"] = True

    def one(c):
        def gone():
            if c.poll(0): raise EOFError  # the check says nothing during a job, so this is its end
        try:
            with c:
                _at_once(c); deliver_challenge(c, key); answer_challenge(c, key)  # as Listener does it with an authkey: nothing is read as an object before that
                m = external()[0]; ok = m is not None and c.recv() == [m.program, *m.args]; c.send(ok)
                while ok:
                    job, cad, limit = c.recv(); _LENT["at"] = float("inf")
                    try:
                        with _LOCK: a, data = _ask(m, job, cad, limit, gone)
                        said = None, a, data
                    except Failed as ex: said = str(ex), None, b""
                    finally: _LENT["at"] = time.monotonic()
                    c.send(said)
        except (AuthenticationError, AssertionError, EOFError, OSError): pass

    def listen():
        while True:
            try: threading.Thread(target=one, args=(ls.accept(),), daemon=True).start()
            except OSError: time.sleep(0.05)

    threading.Thread(target=listen, daemon=True).start(); return f"{ls.address[1]}:{key.hex()}"


def lent_ago():
    """Seconds since the last job of a check ended, 0 while one runs, inf without one."""
    return float("inf") if _LENT["at"] is None else max(0.0, time.monotonic() - _LENT["at"])


def _borrow(m):
    if _LENT["on"] or not (at := os.environ.get("RATCHET_MESHER")): return False
    from multiprocessing import AuthenticationError
    from multiprocessing.connection import Client, answer_challenge, deliver_challenge
    try:
        port, key = at.split(":"); key = bytes.fromhex(key); c = _at_once(Client(("127.0.0.1", int(port)))); answer_challenge(c, key); deliver_challenge(c, key); c.send([m.program, *m.args])
        if c.poll(5) and c.recv(): _S["lent"] = c; return True
        c.close()
    except (AuthenticationError, AssertionError, EOFError, OSError, ValueError): pass
    _give_up(); return False


def _give_up():
    c = _S["lent"]; _S["lent"] = None; os.environ.pop("RATCHET_MESHER", None)
    if c is not None: c.close()


def _ask_lender(c, job, cad, limit, tick):
    c.send((job, cad, limit)); end = time.monotonic() + limit + START_S + 10  # the worker keeps the limit itself
    while not c.poll(0.5):
        try: tick()
        except BaseException: stop(); raise
        if time.monotonic() > end: raise EOFError
    why, a, data = c.recv()
    if why: raise Failed(why)
    return a, data


# --- one body ----------------------------------------------------------------------------------------------------------------------
def _local(e):  # an entry of the engine's local sizes (faces, box or grid, size) as the job names it
    w, s = e
    if not isinstance(w, dict): return {"faces": [int(f) for f in w], "size_mm": float(s)}
    if "grid" not in w: return {"box": {a: [float(x) for x in r] for a, r in w.items() if a in ("x", "y", "z")}, "size_mm": float(s)}
    v = np.asarray(w["v"], dtype=float)
    return {"grid": {"lo": [float(x) for x in w["lo"]], "step": float(w["d"]), "counts": list(v.shape), "sizes": np.round(v.ravel(), 6).tolist()}}


def mesh(m, step, size, curv, local=(), split=(), ids=None, keep=None, boxes=None, level=None, tick=lambda: None, turn=lambda: None):
    """One body meshed by the external mesher: ((node ids, xyz, element ids, tet10 rows, {outside triangle: CAD face}, {CAD face: nodes}), moved),
    the first as engine.meshgmsh gives it. Raises Failed. step: the CAD file; size, curv, local, split: as meshgmsh takes them; ids: {number
    of the CAD face in the file: its id}, None when the numbers are the ids; keep: a name under which the program keeps this mesh, to move it
    onto the next shape of the same name; boxes: {face id: its box (6 numbers)} the faces of this body must lie in, when they are known;
    turn() is called when the program is free for this body."""
    job = {"format": FORMAT, "step": os.path.abspath(step), "size_mm": float(size), "curvature_pts": int(curv or 0)}
    if local: job["local"] = [_local(e) for e in local]
    if split: job["split_planes"] = [{"axis": s["axis"], "at": float(s["at"])} for s in split]
    if ids: job["face_ids"] = [ids.get(k) for k in range(1, max(ids) + 1)]
    if keep: job["keep"] = keep
    cad = oskit.read(step)
    with _LOCK: turn(); a, data = _ask(m, job, cad, LIMIT_S.get(level, LIMIT_S[None]), tick)
    try: return read(data, boxes, 1e-3 * size, lambda faces: exact_boxes(step, {(ids or {}).get(k, k): k for k in ids or boxes}, faces)), bool(a.get("moved"))
    except ValueError as ex: raise Unusable(f"the mesh of {m.name} is not usable: " + (str(ex) if data else "there is no mesh"))


def exact_boxes(step, number, faces):
    """{face id: its box, computed from the exact surface} for these faces of the CAD file, {} when it cannot be read. number: {face id: number of
    the face in the file}. The quick box that Gmsh gives (OCCT's BRepBndLib::Add) is too small for some pieces of a torus: the
    face's own edges lay up to 0.07 mm outside it (2026-12-27). Reading the file for this one takes about 0.1 s, so only a face in doubt gets it."""
    try:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as FaceMap
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp
        r, m, out = STEPControl_Reader(), FaceMap(), {}
        if r.ReadFile(str(step)) != IFSelect_RetDone: return {}
        r.TransferRoots(); TopExp.MapShapes_s(r.OneShape(), TopAbs_FACE, m)
        for f in faces:
            b = Bnd_Box(); BRepBndLib.AddOptimal_s(m.FindKey(number[f]), b, False, False); lo, hi = b.CornerMin(), b.CornerMax()
            out[f] = [lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()]
        return out
    except Exception: return {}  # OCCT raises classes of its own; without the exact box the quick one decides


def read(data, boxes=None, tol=0.0, exact=None):
    """The mesh file (the table in CONTRACT.md) as engine.meshgmsh gives a mesh. Raises ValueError when it is not whole or a face is not where it
    belongs. exact(faces) gives the exact boxes of the faces that have a node outside their box in `boxes`."""
    if len(data) < 48 or data[:8] != b"MESHFIL1": raise ValueError("the file is not in the agreed format")
    _, ver, _, n, ne, nt, nf = struct.unpack_from("<8sIIQQQQ", data, 0)
    if ver != 1: raise ValueError(f"the file has version {ver}, this app reads version 1")
    if len(data) != 48 + 8 * (4 * n + 10 * ne + 4 * nt + 2 * nf): raise ValueError("the file is cut off")
    if not (n and ne and nt): raise ValueError("it is empty")
    at, out = 48, []
    for kind, rows, cols in (("<i8", n, 1), ("<f8", n, 3), ("<i8", ne, 10), ("<i8", nt, 4), ("<i8", nf, 2)):
        out.append(np.frombuffer(data, kind, rows * cols, at).reshape(rows, cols)); at += 8 * rows * cols
    ids, X, en, tri, fn = out; ids = ids[:, 0]
    if ids[0] < 1 or (np.diff(ids) <= 0).any(): raise ValueError("its node numbers are not in order")
    at_ = arrays.places(ids); row = lambda a: np.minimum(at_(a), n - 1)
    for a in (en, tri[:, :3], fn[:, 1]):
        if (ids[row(a)] != a).any(): raise ValueError("it names a node that it does not have")
    if not np.isfinite(X).all(): raise ValueError("a coordinate is not finite")
    if (np.diff(fn[:, 0]) < 0).any(): raise ValueError("its faces are not in order")
    at = np.flatnonzero(np.r_[len(fn) > 0, np.diff(fn[:, 0]) > 0]); fc = fn[at, 0]
    if boxes:
        if set(fc.tolist()) != set(boxes): raise ValueError(f"face {min(set(fc.tolist()) ^ set(boxes))} is missing or not known")
        P, per = X[row(fn[:, 1])], np.diff(np.r_[at, len(fn)])
        def outside(of): B = np.repeat(np.array([of[f] for f in fc.tolist()], dtype=float), per, axis=0); return ((P < B[:, :3] - tol) | (P > B[:, 3:] + tol)).any(axis=1)
        off = outside(boxes)
        if off.any() and exact: off &= outside({**boxes, **exact(np.unique(fn[off, 0]).tolist())})
        if off.any(): raise ValueError(f"face {fn[off.argmax(), 0]} is not where the CAD model has it")
    fid = arrays.Faces(tri[:, :3], tri[:, 3])
    on, at = fn[:, 1].tolist(), [*at.tolist(), len(fn)]
    return ids, X.ravel(), np.arange(1, ne + 1), en[:, CCX_ORDER].ravel(), fid, {f: set(on[a:b]) for f, a, b in zip(fc.tolist(), at, at[1:])}
