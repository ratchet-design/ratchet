"""A rough estimate of time and memory for a part's first check, before anything is meshed (Gap 19). The node count comes
from the CAD's volume and faces and the element sizes the setup asks for (curved faces and mesh.local included), the time
from the node count, how many times the solver has to solve (load steps, contact, nonlinear material, time steps) and which
solver runs. Every finished solve on this PC is written down (parts folder, .run-history.json: node counts, seconds, bytes,
contact or not; no names), and what really happened against these formulas corrects the next estimate. Rough: within a
factor of about two on the runs it was fitted to; the text also says what the extra mesh passes would take."""
import hashlib
import json
import math
import os
import statistics
import zlib
from pathlib import Path

import oskit
import contract
import solvers
from contract import ccx_exe, rj

FILL, SKIN, CURVE, FEW, INSIDE = 4.2, 5.6, 57.0, 230, 5.5  # fine nodes, fitted on 156 meshes of 13 shapes: per V/s^3, per A/s^2, per extra element on a curved face, and always; INSIDE per V/s^3 of a mesh.local box
SHELL_A = 4.9  # shell nodes per A/s^2
START_S, NODE_S, PICTURES_S, THIRD_S = 7.0 if os.name == "nt" else 3.0, 7e-5, 8.0, 0.8  # seconds of a coarse+fine check beside the solver: start (Windows reads the programs from the disk far slower), then meshing and pictures per fine node; PICTURES_S more for vibration results; THIRD_S instead of START_S for a third mesh, which reads no CAD again
SOLVE_S, MANY_N, STOCK_N, STOCK_TURN, PLAIN = 1.3e-4, 1e5, 4e4, 3, 1.73  # seconds per node of one linear solve, times 1 + nodes / MANY_N; without the fast library 1 + nodes / STOCK_N, and at least STOCK_TURN times as long where it iterates; where it solves once PLAIN * (nodes / MANY_N)^0.87 (strap, angle and rocker arm, 8,000 to 69,000 nodes on 4 cores, 2026-12-23)
TURN, PEEL, PEEL_N = 5, 80, 8e3  # contact, in linear solves: per load step that keeps a joint closed, times (nodes / PEEL_N)^0.5; once more for a run whose load pulls one open (engine.py level_solve then solves again with the slower contact method), times (nodes / PEEL_N)^0.75, as more nodes open and close
GRIP = 10  # the same where every contact has friction, whatever the size: counted 9 or 10 per load step from 4,900 to 39,800 nodes. Friction makes the equations unsymmetric: twice the work of a solve (measured on two bolted plates, 2026-12-23: without the fast library on 2 cores, with an external solver on 3)
ROUND = 3  # a contact that starts at a point or a line, a round face on a flat one: so many times the work of two flat faces, because the area grows with the load
ADDED = (2.6, 9e-6, 1.7e-6)  # with an external solver: seconds of the start, of meshing and drawing per fine node, of one linear solve per node (measured 2026-12-23: checks of 28,900 to 349,000 nodes on 4 cores, of 16,500 to 76,800 on 2 and 3; its solves at 50,000). The first two are for 4 cores and grow with fewer: 76,800 nodes took 4.4 s on 3 and 6.3 s on 2
ADDED_TURN, ADDED_BOTH, ADDED_BYTES = {"contact": 3, "grip": GRIP, "large": 7, "rubber": 16, "plastic": 8, "shell": 8}, 60, 4e3  # its linear solves per load step, whatever the size; the same for contact together with one of the next three; its memory per node
ADDED_ROW = 3  # the runs of the history that belong to the figures above; a new number when they change
BASE_BYTES = 0.3e9  # the program itself (solvers.ccx_bytes has it inside)
SURE, LONG_S = 3, 60  # forecast(): so many timed checks of a kind, or a check of at least so many seconds
HISTORY, KEEP, TOOK = ".run-history.json", 50, ".mcp/took.json"  # HISTORY sits in the parts folder (a file, so no part listing sees it); TOOK in the part: its own last check


def shape_file(pd, step):
    """Where the drawing of a mating part's STEP file is kept (studio.shape); beside it, as .size, its volume and box."""
    s = step.stat(); return pd / ".mcp" / "shapes" / f"{hashlib.sha1(f'{step.name} {s.st_mtime_ns} {s.st_size}'.encode()).hexdigest()[:16]}.json"


def volume(pd, m):
    try: v = rj(shape_file(pd, pd / m["step"]).with_suffix(".size"))["volume_mm3"]; return v if num(v) else None
    except (OSError, KeyError, TypeError): return None


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def contact(setup):
    return any(isinstance(c, dict) and c.get("type") == "contact" for c in (setup.get("connections") or []))


def grips(setup):
    """Contact, all of it with friction, and nothing else that iterates."""
    return contact(setup) and all(num(c.get("friction")) for c in setup["connections"] if c.get("type") == "contact") and not (setup.get("nonlinear") or setup.get("time") or rubber(setup))


def pulled(pd, setup):
    """Whether a load pulls a contact joint open: a force with a clear part along the joint's normal, away from the body on its other side."""
    props = rj(pd / "cad" / "props.json"); faces = {f.get("id"): f for f in rj(pd / "cad" / "faces.json") or [] if isinstance(f, dict)}; named = setup.get("regions") or {}
    def spot(r):  # (body, axis, coordinate) of a region on a plane across x, y or z; axis None where it is no such plane
        body = None
        for _ in range(9):
            if isinstance(r, str): r = named.get(r)
            if not isinstance(r, dict): break
            body = body or r.get("body"); p = r.get("plane")
            if isinstance(p, dict) and p.get("axis") in ("x", "y", "z"): return body or "PART", "xyz".index(p["axis"]), p["at"]
            for i in r.get("faces") or []:
                b = (faces.get(i) or {}).get("bbox") or []
                if body in (None, "PART") and len(b) == 6 and faces[i].get("type") == "Plane" and (k := next((k for k in range(3) if abs(b[k + 3] - b[k]) < 1e-6), None)) is not None: return "PART", k, b[k]
            r = next(iter(r.get("and") or r.get("or") or []), None)
        return body or "PART", None, None
    for c in setup.get("connections") or []:
        if c.get("type") != "contact": continue
        ends = [spot(c.get("a")), spot(c.get("b"))]; k, at = next(((k, at) for _, k, at in ends if k is not None), (None, None))
        if k is None: continue
        lo, hi = props["bbox"][0][k], props["bbox"][1][k]; up = 1 if (lo + hi) / 2 > at else -1  # the side the part is on
        for l in [*(setup.get("loads") or []), *(l for s in setup.get("steps") or [] for l in s.get("loads") or [])]:
            v = l.get("vector") if l.get("type") in ("force", "distributed") else l.get("force") if l.get("type") in ("bearing", "remote", "joint") else None
            if v and spot(l.get("region"))[0] in {b for b, *_ in ends} and v[k] * (up if spot(l.get("region"))[0] == "PART" else -up) > 0.1 * math.hypot(*v): return True
    return False


def rounded(pd, setup):
    """Whether a contact presses a round face on a flat one."""
    faces = [f for f in rj(pd / "cad" / "faces.json") or [] if isinstance(f, dict)]; types = {f.get("id"): f.get("type") for f in faces}; named = setup.get("regions") or {}
    def inside(f, box): b = f.get("bbox") or []; return len(b) == 6 and all(b["xyz".index(k) + 3] >= lo and b["xyz".index(k)] <= hi for k, (lo, hi) in box.items())
    def flat(r, across, depth=9):  # True, False or None: not known. across: the axes of the planes the contact names
        if isinstance(r, str): r = named.get(r)
        if not isinstance(r, dict) or not depth: return None
        if "plane" in r: across.add(r["plane"].get("axis")); return True
        if "faces" in r: return next((types[i] == "Plane" for i in r["faces"] if i in types), None)
        if "and" in r or "or" in r: got = [flat(x, across, depth - 1) for x in r.get("and") or r["or"]]; return True if True in got else False if False in got else None
        if "box" in r and r.get("body") in (None, "PART"):  # the part's own faces there: round, and none of them lies along the other end's plane
            here = [f for f in faces if inside(f, r["box"])]; ks = ["xyz".index(k) for k in across if k in ("x", "y", "z")]
            return None if not ks or not any(f.get("type") != "Plane" for f in here) else any(f.get("type") == "Plane" and any(abs(f["bbox"][k + 3] - f["bbox"][k]) < 1e-6 for k in ks) for f in here)
        return False if "cylinder" in r or "ellipse" in r else None
    for c in setup.get("connections") or []:
        if c.get("type") != "contact": continue
        across = set(); flat(c.get("a"), across); flat(c.get("b"), across)
        if {flat(c.get("a"), across), flat(c.get("b"), across)} == {True, False}: return True
    return False


def solid(vol, faces, lo, hi, h, cp, local, ratio):
    """Nodes of a solid meshed at size h with cp elements around a full circle (0: off). The size at a point is a blend of the
    small sizes on the curved faces and h, weighted by distance, as gmsh spreads them; averaged over points in the part's box."""
    import numpy as np
    P = lo + (hi - lo) * np.random.default_rng(1).random((300, 3)); area, skin, small, near = 0.0, 0.0, [], []
    at = {i: r["size_mm"] * ratio for r in local for i in r.get("faces") or []}
    for f in faces:
        b = np.array(f["bbox"], float); b0, b1 = b[:3], b[3:]; e = b1 - b0; hc = min(h, at.get(f.get("id"), h))
        if f.get("type") != "Plane":
            r = f.get("radius") or max(float(e.min()), 1e-3)
            hc = min(hc, max(h / 20 if cp else 0, 2 * math.pi * r / max(cp, 7)))  # gmsh puts about 7 elements on a circle by itself
        area += f["area_mm2"]; skin += f["area_mm2"] / hc ** 2
        if hc >= h or len(small) >= 400: continue
        d = np.sqrt((np.maximum(0, np.maximum(b0 - P, P - b1)) ** 2).sum(1))
        for u, v in ((1, 2), (2, 0), (0, 1)):  # a ring (hole, shaft): the distance to its wall, not to its box
            if f.get("type") != "Plane" and abs(e[u] - e[v]) < 1e-3 * e.max() and e[u] > 1e-6:
                d = np.maximum(d, np.abs(np.hypot(P[:, u] - (b0 + b1)[u] / 2, P[:, v] - (b0 + b1)[v] / 2) - e[u] / 2)); break
        small.append(hc); near.append(d)
    boxes = [(r["size_mm"] * ratio, *(np.array([r["box"].get(a, (lo[k], hi[k]))[j] for k, a in enumerate("xyz")], float) for j in (0, 1))) for r in local if isinstance(r.get("box"), dict)]
    for hc, b0, b1 in boxes: small.append(hc); near.append(np.sqrt((np.maximum(0, np.maximum(b0 - P, P - b1)) ** 2).sum(1)))
    s = np.full(len(P), h)
    if small:
        w = 1 / (np.array(near) + 1e-3) ** 1.5; out = 1 / (np.minimum(P - lo, hi - P)[:, np.argsort(hi - lo)[1:]].min(1) + 1e-3) ** 1.5
        s = ((w * np.array(small)[:, None]).sum(0) + out * h) / (w.sum(0) + out)
    flat = area * float(np.mean(1 / s ** 2)); n = FILL * vol * float(np.mean(1 / s ** 3)) + SKIN * flat + CURVE * max(0.0, skin - flat) + FEW
    for hc, b0, b1 in boxes: n += INSIDE * float(np.prod(np.maximum(0, np.minimum(hi, b1) - np.maximum(lo, b0)))) / hc ** 3
    return n


def given_size(setup, vol, box):
    return (setup.get("mesh") or {}).get("size_mm") or max(math.hypot(*box) / 30, (vol if num(vol) else 0) ** (1 / 3) / 10)  # the console's default size (fea-model.js elementSize)


def finer(f, h, rf):
    """(size, area) of the elements a check gives a whole rounded face whose fine mesh has elements of h: five on one radius, or as many as 50,000 more points
    give; up to 100,000 where a long rounding would get less than three on one radius. Fewer still, and the check says that it proves nothing (engine.py too_flat)."""
    r = f.get("radius") or f.get("round_mm"); a = f["area_mm2"]; s = rf * math.sqrt(18 * a / 5e4)  # about 18 more points per element face of that size
    return max(min(r / 5, h), min(s, max(r / 3, s / math.sqrt(2)))), a


def peak(pd, setup):
    """[the mesh.local entry] a check may add for a third mesh (engine.py peak_face: the highest stress sits on a rounded face and has not
    settled), or []. Before a first check of this kind: on the rounded face that takes the most points. After one: on the face it was, if there was one."""
    mesh = setup.get("mesh") or {}; more = mesh.get("auto_passes", 2)
    if not more or contact(setup) or setup.get("shell") or (setup.get("analysis") or "static") != "static" or mesh.get("auto_refine", True) is False: return []
    res = rj(pd / "results.json"); had = None
    if isinstance(res, dict) and (res.get("analysis") or "static") == "static" and (mp := res.get("mesh_passes")): had = {i for q in mp.get("passes") or [] for i in q.get("local_faces") or []}
    props = rj(pd / "cad" / "props.json"); lo, hi = props["bbox"]; size = given_size(setup, props.get("volume_mm3"), [b - a for a, b in zip(lo, hi)]); rf = mesh.get("refine") or 1.5
    own = {i for r in mesh.get("local") or [] for i in r.get("faces") or []}; out = []
    for f in rj(pd / "cad" / "faces.json") or []:
        r = f.get("radius") or f.get("round_mm")
        if not num(r) or not num(f.get("area_mm2")) or f.get("id") in own or had is not None and f.get("id") not in had: continue
        s, a = finer(f, size / rf, rf)
        if s < 1.01 * size / rf: out.append((a / s ** 2, f["id"], s))
    return [{"faces": [i], "size_mm": s} for _, i, s in sorted(out)[-1:]]


def rings(pd, setup, npass=1):
    """[{"points": n}]: what a third mesh adds under the heads and nuts of the bolts after npass meshes of the whole part (engine.py peak_rings), or []: no bolt, or its hole was not measured yet."""
    import assembly
    mesh = setup.get("mesh") or {}
    if not mesh.get("auto_passes", 2) or mesh.get("auto_refine", True) is False or setup.get("shell") or (setup.get("analysis") or "static") != "static" or not any(c.get("type") == "bolt" for c in setup.get("connections") or []): return []
    res = rj(pd / "results.json"); mp = res.get("mesh_passes") if isinstance(res, dict) else None
    if mp and not any("local_points" in q for q in mp.get("passes") or []): return []  # the last check needed none, or had no time for it
    rf = mesh.get("refine") or 1.5; n = sum(INSIDE * b["mm3"] * (1 - rf ** -3) / (s * rf ** -npass) ** 3 for b, s in assembly.bolt_rings(setup, str(pd), rf, known=True))
    return [{"points": n}] if n else []


def guess(pd, npass=1, extra=()):
    """(fine nodes by the formula in mesh pass npass, contact; extra: mesh.local entries the check adds itself, or their points) from cad/props.json, cad/faces.json and setup.json, or None without CAD numbers."""
    import numpy as np
    import assembly
    props = rj(pd / "cad" / "props.json"); setup = rj(pd / "setup.json"); faces = rj(pd / "cad" / "faces.json")
    setup = setup if isinstance(setup, dict) else {}
    try:
        vol = props["volume_mm3"]; lo, hi = (np.array(b, float) for b in props["bbox"]); x, y, z = (float(v) for v in hi - lo)
        mesh = setup.get("mesh") or {}
        size = given_size(setup, vol, (x, y, z))
        rf = mesh.get("refine") or 1.5; ratio = rf ** -npass; h = size * ratio; cp = mesh.get("curvature_pts") or 0; cp = cp / ratio if cp >= 16 else cp; sh = setup.get("shell")
        if not (num(vol) or sh) or not num(h): return None
        faces = [f for f in faces if num(f.get("area_mm2")) and len(f.get("bbox") or []) == 6] if isinstance(faces, list) else []
        mates = setup.get("mating_parts") or []; inner = [m for m in mates if m.get("solid") and not m.get("step")]; S = {s["solid"]: s for s in (assembly.load(pd) or {}).get("solids") or [] if s["file"] == "PART"} if setup.get("part_solid") else {}
        if used := [S[k] for k in (setup.get("part_solid"), *(m["solid"] for m in inner)) if k in S]:  # of a STEP with several solids only those the model uses
            vol = sum(s["volume_mm3"] for s in used); on = {i for s in used for i in s["faces"]}; faces = [f for f in faces if f.get("id") in on] or faces
        if sh:
            on = [f for f in faces if sh.get("faces") == "all" or f.get("id") in sh["faces"]]
            n = SHELL_A * (sum(f["area_mm2"] / min(h, 2 * math.pi * (f.get("radius") or h * cp or h) / max(cp, 7)) ** 2 for f in on) if on else (vol / sh["thickness_mm"] or x * y + y * z + z * x) / h ** 2)
        else: n = solid(vol, faces or [{"type": "Plane", "area_mm2": 2 * (x * y + y * z + z * x), "bbox": [*lo, *hi]}], lo, hi, h, cp, mesh.get("local") or [], ratio) + sum(18 * finer(f, size / rf, rf)[1] / (e["size_mm"] * ratio) ** 2 for e in extra for f in faces if f.get("id") in (e.get("faces") or []))  # 18: engine.py peak_face; measured 18 and 23  # no faces.json: the box's
        n *= 1 + sum(v / vol * (m.get("mesh_scale") or 1) ** -3 if num(vol) and (v := volume(pd, m)) else 1 for m in mates if m not in inner) + sum(S[m["solid"]]["volume_mm3"] / vol * ((m.get("mesh_scale") or 1) ** -3 - 1) for m in inner if m["solid"] in S)  # one that was never drawn counts like the part: the page's mesh_scale gives a smaller one as many elements. A solid of the part's own STEP is in its volume and faces already
        return float(n) + sum(e.get("points") or 0 for e in extra), contact(setup)
    except (TypeError, KeyError, ValueError, AttributeError, ZeroDivisionError, OverflowError, IndexError):
        return None  # no CAD yet, or a setup the engine will refuse in words


def rubber(setup):
    return any(isinstance(b, dict) and isinstance(b.get("material"), dict) and b["material"].get("hyperelastic") for b in (setup, *(setup.get("mating_parts") or [])))


def iterates(setup):
    return bool(contact(setup) or setup.get("nonlinear") or setup.get("time") or rubber(setup))


def added():
    """An external solver is installed and switched on: it solves these models, in other times than CalculiX."""
    return solvers.external()[0] is not None


def solves(setup, nodes=PEEL_N, pull=False, own=False, round_=False):
    """How much solver work a level takes, counted in linear solves (medians of about 230 finished runs of all types; contact, rubber and plasticity from the runs of its test)."""
    an = setup.get("analysis") or "static"; nl = setup.get("nonlinear") or {}; touch = contact(setup); bolt = any(c.get("type") == "bolt" for c in setup.get("connections") or [])
    more = (nodes / PEEL_N) ** 0.75; turn = GRIP if grips(setup) else TURN * (nodes / PEEL_N) ** 0.5 if touch else 18 if nl.get("large_deflection") else 8 if rubber(setup) else 4 if nl.get("plasticity") else 0  # one load step that iterates
    if own:
        on = {"contact": touch, "grip": grips(setup), "large": nl.get("large_deflection"), "rubber": rubber(setup), "plastic": nl.get("plasticity"), "shell": setup.get("shell")}; more = pull = 0
        turn = ADDED_BOTH if touch and (on["large"] or on["rubber"] or on["plastic"]) else max((v for k, v in ADDED_TURN.items() if on[k]), default=0)
    if touch and round_: turn *= ROUND
    t = setup.get("time") or {}; steps = t["end_s"] / t["dt_s"] * ((setup.get("mesh") or {}).get("refine") or 1.5) if t else 0  # the time step follows the mesh
    if own and t: return steps * (0.04 if an == "thermal" else 0.7 if touch else 0.1)
    if own and an not in ("static", "thermal", "thermal_stress"): return 4.5 * (turn or 1) ** 0.5 + (turn or 1) * bool(setup.get("preload"))
    if an == "transient": return steps * (4 if touch else 0.6 if turn else 0.45)
    if an == "thermal": return 0.15 * max(steps, 1)  # one unknown per node, not three
    if an == "thermal_stress": return max(0.5 * steps, 2, turn)
    if an in ("static", None): return (len(setup.get("steps") or [1]) + (1 if bolt else 0)) * (turn or 1) + PEEL * more * bool(touch and pull)
    return 1.7 + (turn or 1) * bool(setup.get("preload"))  # modal, buckle, harmonic, random, shock


def history(parts):
    rows = rj(parts / HISTORY)
    return [r for r in rows if isinstance(r, dict) and all(num(r.get(k)) for k in ("nodes", "guess", "s", "formula_s"))] if isinstance(rows, list) else []  # rows without "formula_s" belong to an older formula


def seconds(nodes, setup, pull=False, later=False, round_=False):
    """Of a coarse and a fine level with this many fine nodes; pull: a load pulls a contact joint open; round_: a round face presses on a flat one; later: of a later mesh pass, which solves the fine one only."""
    vib = (setup.get("analysis") or "static") in ("modal", "buckle", "harmonic", "random", "shock"); few = max(1, 8 / contract.cores()) ** 0.5  # the figures are from a PC with 8 cores
    if added(): start, node, one = ADDED; one *= 2 if grips(setup) else 1; return (start + node * nodes) * few / 2 ** 0.5 + (1 if later else 1.2) * solves(setup, nodes, own=True, round_=round_) * one * nodes * few
    slow = 1 + nodes / MANY_N if contract.fast_ccx(ccx_exe()) else max(1 + nodes / STOCK_N, STOCK_TURN) if iterates(setup) and not grips(setup) else PLAIN * (nodes / MANY_N) ** 0.87 * (2 if grips(setup) else 1)
    slow *= few
    return START_S + NODE_S * nodes + PICTURES_S * vib + (1 if later else 1.2) * solves(setup, nodes, pull, round_=round_) * SOLVE_S * nodes * slow  # 1.2: the coarse level, mostly beside the fine one


def third(pd, setup, npass=1, fix=1.0, extra=None):
    """Seconds of the third mesh a check may add (peak), by the formula; 0 when none can follow. It solves both levels again, but with smaller elements only under the bolts just the fine one."""
    extra = peak(pd, setup) or rings(pd, setup, npass) if extra is None else extra; has = contact(setup)
    return seconds(guess(pd, npass, extra)[0] * fix, setup, has and pulled(pd, setup), all("points" in e for e in extra), has and rounded(pd, setup)) - (ADDED[0] * max(1, 8 / contract.cores()) ** 0.5 / 2 ** 0.5 if added() else START_S) + THIRD_S if extra else 0


def words(s):
    s = int(float(f"{s:.2g}")) or 1
    return f"{s} s" if s < 120 else f"{round(s / 60)} min" if s < 5400 else f"{s / 3600:.1f} h"


def say(least, most):
    a, b = words(least), words(most); same = a.split()[1] == b.split()[1]
    return f"about {b}" if most < 1.5 * least else f"{a.split()[0] if same else a} to {b}"


def whole(pd, setup, ran, up, extra, fix=1.0):
    """Seconds by the formula of a run of ran mesh passes over the whole part (up: 1 when the first one began a mesh coarser) and of a third mesh with the entries extra."""
    has = contact(setup); pull, round_ = has and pulled(pd, setup), has and rounded(pd, setup)
    return sum(seconds(guess(pd, k - up)[0] * fix, setup, pull, k > 1, round_) for k in range(1, ran + 1)) + third(pd, setup, ran - up, fix, extra)


def room():
    """The most points a finer mesh that follows by itself may have here (engine.py no_next_pass)."""
    try: import psutil; mem = solvers.ccx_nodes(0.9 * min(psutil.virtual_memory().total, float(os.environ.get("RATCHET_MEMORY_GB") or 0) * 1e9 or math.inf))
    except Exception: mem = math.inf
    return min(int(os.environ.get("MAX_NODES") or 0) or math.inf, mem)


def kept(setup): return zlib.crc32(json.dumps({k: v for k, v in setup.items() if k != "mesh"}, sort_keys=True).encode())  # the setup of a check without its mesh, as one number


def not_settled(pd, setup, last, more):
    """(least, most) seconds by the formula of the check after one that ended without a settled result, when the setup was changed since; else None: it will then take
    as many mesh passes as that one. With another setup the count is open again (a sure Fail ends after one pass, and what repairs it takes more): from one pass to all that may follow, each of them counted with the elements it would have."""
    if last.get("settled") is not False or "mesh" not in last or last["mesh"] == (setup.get("mesh") or {}) and last.get("setup") == kept(setup): return None
    has, up, fix = contact(setup), last["up"], last["fix"]; least = most = whole(pd, setup, 1, up, [], fix)
    for k in range(2, more + 2):
        if 1.15 * guess(pd, k - up)[0] * fix > room(): break
        all_ = whole(pd, setup, k, up, [], fix)
        if has and all_ * last["s"] / last["formula_s"] > contract.WAIT_S: break  # with contact only while the check is done within that time
        most = all_
    return least, most


def estimate(pd):
    """{"nodes", "time_s", "most_s", "say", "memory_gb", "rough": True, "from_runs", "sure", "timed", "text"} or None (no CAD yet, or large movement: how many increments and tries that takes shows only while it runs). nodes and memory_gb: of the first two meshes; time_s: of all that is known to
    run, most_s: with the third mesh when only the check can tell whether one follows; timed: from this part's own last check, not a guess; say: both in words; the text also names what a finer mesh of the whole part takes."""
    setup = rj(pd / "setup.json"); setup = setup if isinstance(setup, dict) else {}
    g = None if isinstance(setup.get("nonlinear"), dict) and setup["nonlinear"].get("large_deflection") else guess(pd)
    if not g: return None
    nodes, has = g; own = added(); rows = [r for r in history(pd.parent) if r.get("added") == (ADDED_ROW if own else None)]; same = [r for r in rows if bool(r.get("contact")) == has]
    def ratio(values, lo, hi): return min(hi, max(lo, statistics.median(values))) ** (len(values) / (len(values) + 1)) if values else 1  # one run alone corrects only half (in powers)
    more = (setup.get("mesh") or {}).get("auto_passes", 2); fix = ratio([r["nodes"] / r["guess"] for r in rows], 0.2, 5); nodes *= fix
    try:
        pull, round_ = has and pulled(pd, setup), has and rounded(pd, setup); secs = seconds(nodes, setup, pull, round_=round_); late = ratio([r["s"] / r["formula_s"] for r in same], 0.1, 10)
        base = 1; ends = has and more and (setup.get("analysis") or "static") == "static"  # such a check goes finer by itself only while it is done within contract.WAIT_S (engine.py Later, no_next_pass)
        if ends and secs * late > contract.WAIT_S: base = 0; nodes = guess(pd, 0)[0] * fix; secs = seconds(nodes, setup, pull, round_=round_); next_ = seconds(guess(pd, 1)[0] * fix, setup, pull, True, round_) * late
        else: next_ = more and seconds(guess(pd, 2)[0] * fix, setup, pull, True, round_) * late
        longer = f" No finer mesh follows by itself: with contact it would take at least {words(next_)} more." if ends and secs * late + next_ > contract.WAIT_S else f" If the result still changes, a finer mesh follows: about {words(next_)} more{', longer for each one after it' if more > 1 else ''}." if more else ""
    except (TypeError, KeyError, ValueError, AttributeError, ZeroDivisionError, OverflowError, IndexError): return None  # a setup the engine will refuse in words
    secs *= late; most = secs; open_ = None; timed = False; beside = [r["beside"] for r in same if num(r.get("beside"))]; around = statistics.median(beside) if beside else 0; sure = len(beside) >= SURE  # around: what a check takes beside the engine's own seconds
    try:
        res = rj(pd / "results.json") or rj(pd / ".mcp" / "prev" / "results.json"); last = rj(pd / TOOK) if res else None;  # while a check runs the last result stands aside (jobs.set_aside): the forecast stays the one the page showed before it
        add = third(pd, setup, base, fix); add = 0 if ends and secs + add * late > contract.WAIT_S else add
        if isinstance(last, dict) and last.get("analysis") == (setup.get("analysis") or "static") and last.get("added") == (ADDED_ROW if own else None) and last.get("contact", has) == has and num(last.get("s")) and num(last.get("formula_s")):  # this part's own last check: what it took, times what the formula says of a changed setup
            own_ = {i for r in (setup.get("mesh") or {}).get("local") or [] for i in r.get("faces") or []}; again = [e for e in last["third"] if not own_ & set(e.get("faces") or [])]  # a face that has a size of its own now gets no third mesh (engine.py peak_face)
            open_ = not_settled(pd, setup, last, more); least_, most_ = open_ or [whole(pd, setup, last["ran"], last["up"], again, last["fix"])] * 2
            secs, most = (last["s"] * v / last["formula_s"] for v in (least_, most_))
            timed = not open_
            if num(last.get("beside")): around, sure = last["beside"], True
        else: most = secs + add * late; secs = most if res else secs
    except (TypeError, KeyError, ValueError, AttributeError, ZeroDivisionError, OverflowError, IndexError): pass
    secs += around; most += around; sure = sure or secs >= LONG_S
    if not (timed or open_):  # another part than the timed ones: the most is what the slowest of the last checks of its kind took against the same figures
        most *= min(10, max([1, *((r["s"] + r["beside"]) / (r["formula_s"] * late + around) for r in same[-10:] if num(r.get("beside")))]))
    ran_ = [r for r in same if num(r.get("peak"))]; of = lambda n: solvers.ccx_bytes(n, has, bool(setup.get("shell")))
    if own: need = BASE_BYTES + nodes * (min(80e3, max(1e3, statistics.median(r["peak"] / r["nodes"] for r in ran_))) if ran_ else ADDED_BYTES)
    else: need = of(nodes) * (min(2, max(0.25, statistics.median(r["peak"] / of(r["nodes"]) for r in ran_))) if ran_ else 1)
    gb = round(need / 1e9, 1); n = int(float(f"{max(nodes, 100):.2g}"))
    seen = f", corrected by {len(same)} earlier run{'s' * (len(same) > 1)} on this PC" if same else ""
    if open_: longer = f" The last check did not settle. If this one does not either, finer meshes follow: up to about {words(most)} in all." if most > secs else ""
    up_to = "" if open_ else f" If peak stress does not settle on a rounding or under a bolt, a third mesh follows: about {words(most)} in all." if say(secs, most) != f"about {words(secs)}" else ""
    return {"nodes": n, "time_s": int(float(f"{secs:.2g}")) or 1, "most_s": int(float(f"{most:.2g}")) or 1, "say": say(secs, most), "memory_gb": gb, "rough": True, "from_runs": len(same), "sure": sure, "timed": timed,
            "text": f"Estimate: about {words(secs)} and {gb} GB of memory (about {n} nodes){seen}.{up_to}{longer}"}


def forecast(pd):
    """The estimate where runs support it, else None: a long check, one of a part that was checked before, or one of a kind this PC has timed SURE times. A short one takes up to eight times the formula: starting, reading the shape and the live numbers beside it weigh more there than the solve."""
    e = estimate(pd); return e if e and e["sure"] else None


def record(pd, wall=None):
    """After a finished solve (jobs.py): what it really took, beside what the formula said. wall: the whole job's seconds, without the queue. Never fails the job."""
    try:
        t = rj(pd / "fea" / "timing-full.json"); res = rj(pd / "results.json") or {}; setup = rj(pd / "setup.json") or {}
        mp = res.get("mesh_passes") or {}; own = [q for q in mp.get("passes") or [] if "local_mm" in q]; ran = (mp.get("run") or 1) - len(own); up = int(bool(mp.get("passes")) and mp["passes"][0]["coarse_mm"] > 1.01 * mp["start_size_mm"])  # up: the given mesh was the finer one of the first pass
        rf = (setup.get("mesh") or {}).get("refine") or 1.5; extra = [{"faces": q["local_faces"], "size_mm": q["local_mm"] * rf ** (ran - up)} for q in own if q.get("local_faces")] + [{"points": q["local_points"]} for q in own if "local_points" in q]; g = guess(pd, ran - up, extra)
        if not (g and isinstance(t, dict)) or t.get("stages") and not any(k.endswith(".solve") for k in t["stages"]): return  # judged again, nothing solved: its seconds say nothing
        laps = t.get("passes") or [t]; first = [k.split(".", 1)[1] for k in laps[0].get("stages") or {} if "." in k]
        if len(laps) < (mp.get("run") or 1) and "stages" in t or first and not {c.log[:-4] for c in (solvers.CalculiX, solvers.External)} & set(first): return  # it went on from the meshes of the run before: its seconds are not those of all its passes
        nodes, secs = (t.get("nodes") or {}).get("fine"), t.get("total_s")
        if not (num(nodes) and num(secs)): return
        beside = {"beside": round(max(wall - secs, 0.1), 1)} if num(wall) else {}
        fix = nodes / g[0]; took = whole(pd, setup, ran, up, extra, fix)
        (pd / TOOK).parent.mkdir(exist_ok=True); oskit.save(pd / TOOK, json.dumps({"s": secs, **beside, "formula_s": took, "fix": fix, "ran": ran, "up": up, "contact": g[1], "third": extra, "analysis": setup.get("analysis") or "static", "added": ADDED_ROW if added() else None, "mesh": setup.get("mesh") or {}, "setup": kept(setup), "settled": mp.get("proven")}))
        peak = (res.get("mesh") or {}).get("ccx_peak_bytes")
        row = {"nodes": nodes, "guess": round(g[0]), "s": secs, "formula_s": round(took, 1), "peak": peak if num(peak) else None, "contact": g[1], **beside, **({"added": ADDED_ROW} if added() else {})}
        oskit.save(pd.parent / HISTORY, json.dumps((history(pd.parent) + [row])[-KEEP:]))
    except (OSError, ValueError, TypeError, AttributeError, KeyError, ZeroDivisionError, IndexError):
        pass
