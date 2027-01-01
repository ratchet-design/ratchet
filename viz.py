"""python viz.py <part_dir> [tag] [--step name] -> <part_dir>/viz/<tag>.json (see CONTRACT.md, Viz)."""
import functools, hashlib, json, math, os, re, subprocess, sys, tempfile, threading
import oskit  # first: puts the environment's DLL folders on PATH, or numpy's BLAS/LAPACK dies (oskit.fix_dll_path)
import numpy as np
import contract, picwait, solvers, thermal

AX = {"x": 0, "y": 1, "z": 2}
_GMSH_LOCK = threading.Lock()  # serialize gmsh tessellation if engine.py calls viz.main from worker threads


def clusters(P, start, gap, most=3):
    """The points P (n, 3) split into spots: each spot is the points linked to its first point by steps of at most gap mm. The first
    spot holds P[start] (the peak); then the remaining points, up to `most` spots. A local mode often moves a few nodes at two places far
    apart: one box or zoom around all of them covered half the part. Returns a list of index arrays into P."""
    P = np.asarray(P, float); left = np.ones(len(P), bool); out = []
    while left.any() and len(out) < most:
        s0 = start if not out else int(np.flatnonzero(left)[0])
        inc = np.zeros(len(P), bool); inc[s0] = True; fr = [s0]
        while fr:
            d = np.linalg.norm(P[:, None, :] - P[fr][None, :, :], axis=2).min(1)
            new = left & ~inc & (d <= gap); inc |= new; fr = list(np.flatnonzero(new))
        out.append(np.flatnonzero(inc)); left &= ~inc
    return out
# C3D10 (CalculiX order): corners 0..3; midsides 4=(0,1), 5=(1,2), 6=(0,2), 7=(0,3), 8=(1,3), 9=(2,3)
TET_FACES = (
    ((0, 1, 2), (4, 5, 6), 3),
    ((0, 1, 3), (4, 8, 7), 2),
    ((0, 2, 3), (6, 9, 7), 1),
    ((1, 2, 3), (5, 9, 8), 0),
)


def read_inp(path):
    txt = open(path, encoding="utf-8").read()
    m_nd = re.search(r"^\*NODE[^\n]*\n", txt, re.M)
    i0 = m_nd.end(); i1 = txt.find("\n*", i0)
    nd = np.fromstring(txt[i0:len(txt) if i1 < 0 else i1].replace(",", " "), dtype=np.float64, sep=" ").reshape(-1, 4)
    m_el = re.search(r"^\*ELEMENT[^\n]*\n", txt, re.M)
    sh = "TYPE=S6" in m_el.group(0)
    j0 = m_el.end(); j1 = txt.find("\n*", j0)
    el = np.fromstring(txt[j0:len(txt) if j1 < 0 else j1].replace(",", " "), dtype=np.int64, sep=" ").reshape(-1, 7 if sh else 11)
    bodies = []
    for m in re.finditer(r"^\*ELSET,\s*ELSET=([A-Za-z0-9_.-]+),\s*GENERATE\s*\n\s*(\d+)\s*,\s*(\d+)", txt, re.M):
        bodies.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return nd[:, 0].astype(np.int64), nd[:, 1:], el[:, 1:7 if sh else 11], bodies  # ids, xyz, tet10 (or S6 tri6) nodes, [(name, e0, e1)]


_D4 = np.frombuffer(b"".join(b"%04d" % i for i in range(10000)), "<u4")  # the text of every group of four digits
_P10 = 10 ** np.arange(19, dtype=np.int64)


def fixed_text(a, dec=0, ends=(), top=None):
    """Numbers as text of one width, for a solver file: (n, m) -> bytes (n, m, width), each number followed by ", " or by what `ends` {column: two bytes} says. dec: digits after the point.
    top: the largest size of a number, when `a` is one piece of a table whose pieces all get the same width.
    Formatted as arrays: one % per row took a quarter of a second at 100,000 nodes."""
    a = np.asarray(a); r = a.ravel()
    if top is None: top = max(r.max(initial=0), -r.min(initial=0))
    w = max(len(str(int(np.rint(top * 10.0 ** dec) if dec else top))), dec + 1); g = -(-w // 4); m = w - dec; T = np.full((len(r), w + 3 + (dec > 0)), 32, np.uint8)
    for at in range(0, len(r), 1 << 14):  # small enough to stay in the cache
        q = r[at:at + (1 << 14)]; t = T[at:at + (1 << 14)]; neg = np.flatnonzero(q < 0); v = np.abs(q); q = v = np.rint(v * 10.0 ** dec).astype(np.int64) if dec else v.astype(np.int64); D = np.empty((len(v), g), "<u4")
        for i in range(g - 1, 0, -1): p = q // 10000; D[:, i] = _D4[q - p * 10000]; q = p
        D[:, 0] = _D4[q]; D = D.view(np.uint8).reshape(len(v), 4 * g)[:, 4 * g - w:]; t[:, 1:1 + m] = D[:, :m]; t[:, -2] = 44  # a blank or the sign, the digits before the point, the point, the digits after it, the separator
        if dec: t[:, 1 + m] = 46; t[:, 2 + m:-2] = D[:, m:]
        for j in range(m - 1): t[v < _P10[w - 1 - j], 1 + j] = 32  # no zeros in front
        t[neg, m - np.maximum(np.searchsorted(_P10, v[neg], "right") - dec, 1)] = 45
    t = T.reshape(*a.shape, T.shape[1])
    for c, e in dict(ends).items(): t[:, c, -2:] = np.frombuffer(e, np.uint8)
    return t


def numbers(a):
    """An array as the inside of a JSON list. Seven digits of the largest value; what does not fit one width (no number, a very small or very large one) is written one by one."""
    a = np.asarray(a).ravel()
    if a.dtype.kind in "iub": t = fixed_text(a[:, None])
    else:
        top = float(np.abs(a).max(initial=0)); dec = 6 - math.floor(math.log10(top)) if math.isfinite(top) and top > 0 else 0
        if not math.isfinite(top) or not -8 <= dec <= 15: return json.dumps([float("%.7g" % x) for x in a.tolist()], separators=(",", ":"))[1:-1].encode()
        t = fixed_text(a[:, None], max(dec, 0))
    return t.tobytes()[:-2]


def json_bytes(d, made=None):
    """A dict as JSON, numpy arrays (also in the dicts inside it) as flat lists. made: the texts of the arrays written before, for files that share some."""
    made = {} if made is None else made
    def one(v):
        if isinstance(v, np.ndarray):
            if id(v) not in made: made[id(v)] = (v, b"[" + numbers(v) + b"]")
            return made[id(v)][1]
        return json_bytes(v, made) if isinstance(v, dict) and any(isinstance(x, np.ndarray) for x in v.values()) else json.dumps(v, separators=(",", ":")).encode()
    return b"{" + b",".join(json.dumps(k).encode() + b":" + one(v) for k, v in d.items()) + b"}"


def _column(b):
    """The inside of a JSON list that numbers() wrote with one width, as an array: the same values as json reads. None when it is not such a list."""
    w = b.find(b",") + 2
    if w < 4 or (len(b) + 2) % w: return None
    T = np.frombuffer(b + b", ", np.uint8).reshape(-1, w).T.copy(); at = np.flatnonzero(T[:, 0] == 46)
    if len(at) > 1 or (T[-2] != 44).any() or (T[-1] != 32).any(): return None
    v = np.zeros(T.shape[1], np.int64); neg = np.zeros(len(v), bool); seen = neg.copy()
    for i, c in enumerate(T[:-2]):
        if i in at:
            if (c != 46).any(): return None
            continue
        d = c - 48; is_d = d < 10; m = c == 45  # unsigned: what lies below "0" becomes large
        if not (is_d | ((m | (c == 32)) & ~seen)).all(): return None
        neg |= m; seen |= is_d; v = v * 10 + np.where(is_d, d, 0)
    if not seen.all(): return None
    v = np.where(neg, -v, v); return v / 10.0 ** (w - 3 - at[0]) if len(at) else v


def load(path):
    """A file that json_bytes wrote, its large lists as arrays read column by column: json made a Python number of each, the longest step before the pictures of a check."""
    data = open(path, "rb").read(); parts, big, i, s = [], [], 0, 0
    while (s := data.find(b'":[', s) + 3) > 2:
        if data[s] not in b" -" or data[s - 4] == 92 or (e := data.find(b"]", s)) - s < 4000 or (a := _column(data[s:e])) is None: continue  # 92: the quote is part of a text
        parts += [data[i:s - 1], b'"\\u0000%d"' % len(big)]; big.append(a); i = s = e + 1
    return json.loads(b"".join([*parts, data[i:]]), object_hook=lambda d: {k: big[int(v[1:])] if type(v) is str and v[:1] == "\0" else v for k, v in d.items()})


_W10 = np.array([10 ** j for j in range(9, -1, -1)], dtype=np.int64)


def read_frd(path, with_100cl=False):  # {"DISP": [array per block], "STRESS": [...]}: rows [node id, values...], blocks in file order (k-th STRESS block = step k)
    data, out, fac, i = open(path, "rb").read(), {}, [], 0  # fac: the value (time, frequency, factor) of each DISP block
    while (i := data.find(b"\n -4  ", i)) >= 0:
        i += 1; name = data[i + 5:data.index(b"\n", i)].split()[0].decode()
        a, e = data.find(b"\n -1", i), data.find(b"\n -3", i)
        if name not in ("DISP", "STRESS", "NDTEMP", "FLUX", "TOSTRAIN", "PE", "VELO") or a < 0 or a > e: continue
        L = data.index(b"\n", a + 1) - a  # data lines are fixed width: L bytes with the newline, 13 + 12 per value
        if (e - a) % L: raise ValueError(f"{path}: uneven {name} data lines")
        blk = np.frombuffer(data, dtype=np.uint8, count=e - a, offset=a + 1).reshape(-1, L); k = (L - 14) // 12
        id_b = blk[:, 3:13]
        is_sp = id_b == 32; is_dig = (id_b >= 48) & (id_b <= 57)
        if (is_sp | is_dig).all():
            ids = np.where(is_dig, id_b - 48, 0).astype(np.int64) @ _W10
        else:
            ids = np.ascontiguousarray(id_b).view("S10").ravel().astype(np.int64)
        vals = np.ascontiguousarray(blk[:, 13:13 + 12 * k]).view("S12").reshape(-1, k).astype(float)
        arr = np.empty((len(ids), 1 + k), dtype=np.float64)
        arr[:, 0] = ids; arr[:, 1:] = vals
        out.setdefault(name, []).append(arr)
        if with_100cl and name == "DISP": fac.append(float(re.match(rb"100CL\s+\d+\s*(\S+)", data[data.rindex(b"100CL", 0, i):i])[1]))
    return (out, fac) if with_100cl else out


def shell_blocks(frd, Sb, Ub, used, X, judge=None):  # S6 results sit on the expanded wedge nodes (frd ids bottom, mid, top: a midside has no mid, ids per deck node are not derivable from the deck ids, so match by position)
    # -> (Sb_mapped, Ub_mapped) with rows [original id, ...]: U = mean of the two surfaces (mid-surface), S = the surface with the larger mises, or the larger judge(stresses) of a material with a rule of its own (strength.side) (the bottom = the skin on a tie within 1%: all six components from one side). Works when Sb is empty (modal/buckle U-only).
    if not Sb and not Ub: return [], []
    from scipy.spatial import cKDTree
    d = open(frd, "rb").read(); a = d.index(b"\n -1", d.index(b"\n    2C")); L = d.index(b"\n", a + 1) - a; e = d.index(b"\n -3", a)
    blk = np.frombuffer(d[a + 1:e + 1], "S1").reshape(-1, L); eid = blk[:, 3:13].copy().view("S10").ravel().astype(np.int64)
    P = blk[:, 13:49].copy().view("S12").reshape(-1, 3).astype(float); pos = dict(zip(eid.tolist(), P)); ids = sorted(pos); lo = []; i = 0  # groups: corner = k, k+1, k+2; midside = k, k+2 (no mid id); the bottom is the group's first id
    while i < len(ids): lo.append(ids[i]); i += 3 if ids[i] + 1 in pos else 2
    lo = np.array([k for k in lo if k + 2 in pos]); A, B = np.array([pos[k] for k in lo]), np.array([pos[k + 2] for k in lo]); tol = 1e-4 * (np.abs(X).max() + 1)  # the frd keeps 6 digits
    out = np.full(len(used), -1)
    for Q in (A, B, (A + B) / 2):  # the deck node is the skin end of its pair (offset +-0.5) or the pair's middle (offset 0)
        dist, k = cKDTree(Q).query(X); out = np.where((out < 0) & (dist < tol), lo[k], out)
    if (out < 0).any(): raise ValueError("job.frd lacks the expanded shell nodes")
    def two(b, k):
        b = b[np.argsort(b[:, 0])]; g = lambda i: b[np.minimum(np.searchsorted(b[:, 0], i), len(b) - 1)]; lw, up = g(out), g(out + 2)
        if (lw[:, 0] != out).any() or (up[:, 0] != out + 2).any(): raise ValueError("job.frd lacks the expanded shell nodes")
        return lw[:, 1:1 + k], up[:, 1:1 + k]
    def mid_u(ub):
        u0, u1 = two(ub, 3)
        return np.column_stack([used, (u0 + u1) / 2])
    def max_s(sb):
        s0, s1 = two(sb, 6); q = judge or mises
        return np.column_stack([used, np.where((q(s1) > 1.01 * q(s0))[:, None], s1, s0)])
    return [max_s(sb) for sb in Sb], [mid_u(ub) for ub in Ub]


def mises(s):
    sxx, syy, szz, sxy, syz, szx = np.moveaxis(s[..., :6], -1, 0)
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy ** 2 + syz ** 2 + szx ** 2))


def principal_stresses(s):
    """Closed-form principal stresses [s3, s2, s1] (ascending) for symmetric 3x3 stress tensors (..., 6) = [sxx, syy, szz, sxy, syz, szx]."""
    s = np.asarray(s, float)
    sxx, syy, szz, sxy, syz, szx = s[..., 0], s[..., 1], s[..., 2], s[..., 3], s[..., 4], s[..., 5]
    q = (sxx + syy + szz) / 3.0
    a, b, c = sxx - q, syy - q, szz - q
    p = np.sqrt(np.maximum((a * a + b * b + c * c + 2.0 * (sxy * sxy + syz * syz + szx * szx)) / 6.0, 0.0))
    nz = p > 0.0
    inv_p = np.where(nz, 1.0 / np.where(nz, p, 1.0), 0.0)
    b00, b11, b22 = a * inv_p, b * inv_p, c * inv_p
    b01, b02, b12 = sxy * inv_p, szx * inv_p, syz * inv_p
    det_b = (b00 * (b11 * b22 - b12 * b12)
             - b01 * (b01 * b22 - b12 * b02)
             + b02 * (b01 * b12 - b11 * b02))
    phi = np.arccos(np.clip(0.5 * det_b, -1.0, 1.0)) / 3.0
    s1 = q + 2.0 * p * np.cos(phi)
    s3 = q + 2.0 * p * np.cos(phi + 2.0 * np.pi / 3.0)
    return np.stack([s3, 3.0 * q - s1 - s3, s1], axis=-1)


class FaceMapError(RuntimeError):
    """cad/facemap.json does not fit the geometry in cad/part.step."""


LIVE_BREP = "part.live.brep"  # in cad/ of the folder a drag is solved in: the shape of the drag instead of a part.step (live.geometry)


def step_key(step_path):
    """What a CAD file's geometry is known by: the sha1 of a STEP file's DATA section (the header carries the export time), or of a whole BREP file."""
    b = oskit.read(step_path)
    return hashlib.sha1(b[b.find(b"DATA;") + 1:]).hexdigest()


def face_map(step_path):
    """{gmsh face number: face id} when the part's face ids were carried over a geometry change (cad/facemap.json beside
    cad/part.step, written by engine.py), or None when gmsh's numbers are the ids. A map made for another geometry is an
    error, never a guess: a face id must not land on another face without saying so."""
    own = os.path.basename(step_path) not in ("part.step", LIVE_BREP)  # one solid taken out of a STEP (assembly.bodies) has its map in a file beside it
    try: fm = json.load(open(step_path + ".faces.json" if own else os.path.join(os.path.dirname(os.path.abspath(step_path)), "facemap.json"), encoding="utf-8"))
    except (OSError, ValueError): return None
    if not isinstance(fm, dict) or not fm.get("map"): return None
    if fm.get("key") != step_key(step_path):
        raise FaceMapError("cad/facemap.json does not belong to cad/part.step: the geometry changed after the face ids were set. Run the part again (the engine matches the faces first), or call inspect_part")
    return {int(k): int(v) for k, v in fm["map"].items()}


def load_step(step_path, split_planes=(), ids=True):
    """ids: the part's faces answer to their carried ids (face_map); False gives gmsh's own numbers."""
    fm = face_map(step_path) if ids else None
    import gmsh
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        occ.importShapes(os.path.abspath(step_path))
        occ.synchronize()
        gmsh.dw_cad_id = None  # set per session: the module object outlives it
        for s in split_planes:
            lo, hi = gmsh.model.getBoundingBox(-1, -1)[:3], gmsh.model.getBoundingBox(-1, -1)[3:]
            m, a = 0.1 * math.dist(lo, hi), AX[s["axis"]]
            u, w = [i for i in range(3) if i != a]
            pts = []
            for cu, cw in ((lo[u] - m, lo[w] - m), (hi[u] + m, lo[w] - m), (hi[u] + m, hi[w] + m), (lo[u] - m, hi[w] + m)):
                c = [0, 0, 0]; c[a], c[u], c[w] = s["at"], cu, cw
                pts.append(occ.addPoint(*c))
            sf = occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)])])
            occ.fragment(occ.getEntities(3), [(2, sf)])
            occ.synchronize()
            for _, t in gmsh.model.getEntities(2):
                if not len(gmsh.model.getAdjacencies(2, t)[0]):
                    occ.remove([(2, t)], True)
            occ.synchronize()
        if split_planes: gmsh.dw_cad_id = cad_ids(gmsh, step_path)
        if fm:  # gmsh's number of each CAD face (a split piece: of the face it is a piece of) -> the id the setup knows the face by
            m = gmsh.dw_cad_id if gmsh.dw_cad_id is not None else {t: t for _, t in gmsh.model.getEntities(2)}
            miss = sorted({u for u in m.values() if u is not None and u not in fm})
            if miss: raise FaceMapError(f"cad/facemap.json has no id for face {miss[0]} of cad/part.step ({len(miss)} in all): call inspect_part")
            gmsh.dw_cad_id = {t: None if u is None else fm[u] for t, u in m.items()}
        return gmsh
    except Exception:
        gmsh.finalize()
        raise


def cad_ids(gmsh, step_path):
    """{face tag after mesh.split_planes: the inspect_part (unsplit CAD) face id it is a piece of, or None for a split plane
    inside the part}. The split renumbers faces; mapping each piece back keeps one face numbering across inspect_part, results and the console.
    A piece lies on its CAD face's surface and inside its bounding box: the CAD STEP is read again into a second model to test that."""
    M, main = {}, gmsh.model.getCurrent()
    new = {}
    for _, t in gmsh.model.getEntities(2):
        if len(gmsh.model.getAdjacencies(2, t)[0]) > 1: M[t] = None; continue
        c = gmsh.model.occ.getCenterOfMass(2, t)
        new[t] = (gmsh.model.getType(2, t), gmsh.model.getBoundingBox(2, t), list(gmsh.model.getClosestPoint(2, t, c)[0]))
    gmsh.model.add("dw-cadref")
    try:
        gmsh.model.occ.importShapes(os.path.abspath(step_path)); gmsh.model.occ.synchronize()
        ref = [(t, gmsh.model.getType(2, t), gmsh.model.getBoundingBox(2, t)) for _, t in gmsh.model.getEntities(2)]
        bb = gmsh.model.getBoundingBox(-1, -1); tol = 1e-4 * max(math.dist(bb[:3], bb[3:]), 1.0)
        for t, (typ, b, p) in new.items():
            cand = [(r, rb) for r, rt, rb in ref if rt == typ and all(rb[i] - tol <= b[i] and b[i + 3] <= rb[i + 3] + tol for i in range(3))] or [(r, rb) for r, _, rb in ref]
            d = lambda r: math.dist(p, gmsh.model.getClosestPoint(2, r, p)[0])
            M[t] = min(cand, key=lambda x: (round(d(x[0]) / tol), math.prod(x[1][i + 3] - x[1][i] + tol for i in range(3))))[0] if cand else t
    finally:
        gmsh.model.remove(); gmsh.model.setCurrent(main)
    return M


def cad_id(gmsh, t):
    """The inspect_part face id of gmsh face t (t itself without a split; None for a split plane inside the part)."""
    m = getattr(gmsh, "dw_cad_id", None)
    return t if m is None else m.get(t, t)


def extract_surface(gmsh):
    nt, nc, _ = gmsh.model.mesh.getNodes()
    P = nc.reshape(-1, 3)
    idx = {int(n): i for i, n in enumerate(nt)}
    tri, fid = [], []
    for _, t in gmsh.model.getEntities(2):
        c = cad_id(gmsh, t)
        if c is None: continue  # a split plane inside the part is not on its surface (it also broke the winding of the faces around it)
        for et, _, en in zip(*gmsh.model.mesh.getElements(2, t)):
            if et != 2: continue
            T = [idx[int(n)] for n in en]
            for a in range(0, len(T), 3):
                tri.append(T[a:a + 3]); fid.append(c)
    return P, np.array(tri, np.int64).reshape(-1, 3), np.array(fid, np.int64)


def round_edges(gmsh, P, tr, fd, bent=0.012):
    """The same triangles with every bent edge cut at its middle point on the CAD surface: a hole of 36 straight pieces gets 72. bent: how far the middle lies off the straight edge, as a share of its length."""
    nt, nc, _ = gmsh.model.mesh.getNodes(); Q = nc.reshape(-1, 3); row = np.zeros(int(nt.max()) + 1, np.int64); row[nt.astype(np.int64)] = np.arange(len(nt)); C, M = [], []
    for _, t in gmsh.model.getEntities(2):
        if cad_id(gmsh, t) is None: continue
        for et, _, en in zip(*gmsh.model.mesh.getElements(2, t)):
            if et == 9: e = row[en.astype(np.int64).reshape(-1, 6)]; C.append(e[:, :3]); M.append(e[:, 3:])
    if not C or sum(map(len, C)) != len(tr) or not np.allclose(Q[np.concatenate(C)], P[tr]): return P, tr, fd
    c, m = np.concatenate(C), np.concatenate(M); a, b = Q[c], Q[np.roll(c, -1, axis=1)]; off = np.linalg.norm(Q[m] - (a + b) / 2, axis=2) / np.maximum(np.linalg.norm(b - a, axis=2), 1e-12); cut = (off > bent) & (off < 0.3)
    n = cut.sum(1); turn = np.where(n == 1, cut.argmax(1), np.where(n == 2, (~cut).argmax(1) + 1, 0)) % 3; k = (np.arange(3) + turn[:, None]) % 3  # turned so that one cut edge is the first, two are the first two
    x, y, z = np.take_along_axis(c, k, 1).T; u, v, w = np.take_along_axis(m, k, 1).T; T, F = [], []
    for want, pieces in ((0, [(x, y, z)]), (1, [(x, u, z), (u, y, z)]), (2, [(u, y, v), (x, u, v), (x, v, z)]), (3, [(x, u, w), (u, y, v), (w, v, z), (u, v, w)])):
        for p in pieces: T.append(np.stack(p, 1)[n == want]); F.append(fd[n == want])
    return Q, np.concatenate(T), np.concatenate(F)


def solid_of_faces(gmsh):
    """{face id: a number per solid}. Pieces of one solid with a split plane between them count as one."""
    up, of = {}, {}
    def root(v):
        while up.setdefault(v, v) != v: v = up[v]
        return v
    for _, t in gmsh.model.getEntities(2):
        c = cad_id(gmsh, t); vs = [int(v) for v in gmsh.model.getAdjacencies(2, t)[0]]
        if c is not None and c in of: vs.append(of[c])
        for v in vs[1:]: up[root(v)] = root(vs[0])
        if c is not None and vs: of[c] = vs[0]
    return {c: root(v) for c, v in of.items()}


def orient_surface(V, tr, fd, solid={}):
    """The triangles with all faces turned outward. solid: solid_of_faces(); two solids that touch can have an edge in common, and which way the one is turned says nothing about the other."""
    bnd = {}
    for fc in np.unique(fd):
        de = {(int(u), int(v)) for a_, b_, c_ in tr[fd == fc] for u, v in ((a_, b_), (b_, c_), (c_, a_))}
        bnd[fc] = {e for e in de if e[::-1] not in de}
    flip = {}
    for f0 in bnd:
        if f0 in flip: continue
        flip[f0] = False; todo = [f0]; comp = [f0]
        while todo:
            f = todo.pop()
            for f2 in bnd:
                if f2 in flip or solid.get(f2) != solid.get(f): continue
                ok = any(e[::-1] in bnd[f2] for e in bnd[f])
                bad = any(e in bnd[f2] for e in bnd[f])
                if ok or bad:
                    flip[f2] = flip[f] ^ (bad and not ok)
                    todo.append(f2); comp.append(f2)
        m = np.isin(fd, comp)
        sg = np.where(np.array([flip[f] for f in fd[m]]), -1.0, 1.0)
        q = tr[m]
        if (sg * np.einsum("ij,ij->i", V[q[:, 0]], np.cross(V[q[:, 1]], V[q[:, 2]]))).sum() < 0:
            for f in comp: flip[f] = not flip[f]
    fl = np.array([flip[f] for f in fd])
    tr[fl] = tr[fl][:, [0, 2, 1]]
    return tr


def tessellate_step(step_path, split_planes=(), keep_face_ids=True, cache=None):
    """Smooth 2D CAD surface mesh from a STEP file -> (V, tri, fid) with consistent outward winding."""
    ck = None
    if cache:
        try:
            from importlib.metadata import version; st = os.stat(step_path)
            fm_ = face_map(step_path) if keep_face_ids else None  # carried face ids are part of what the cached face_ids mean
            ck = json.dumps([st.st_size, st.st_mtime_ns, split_planes, keep_face_ids, version("gmsh"), "cad-ids", "round", "solids"] + ([sorted(fm_.items())] if fm_ else []), sort_keys=True)  # cad-ids: split pieces carry CAD face ids
            with np.load(cache) as z:
                if str(z["key"]) == ck: return z["V"], z["tr"], z["fd"]
        except Exception: pass
    with _GMSH_LOCK:
        r_ = _tessellate_apart(step_path, split_planes, keep_face_ids)
    if cache and ck and r_ is not None:
        try: tmp = f"{cache}.{os.getpid()}.tmp.npz"; np.savez(tmp, key=ck, V=r_[0], tr=r_[1], fd=r_[2]); os.replace(tmp, cache)
        except Exception: pass
    return r_


def _tessellate_apart(step_path, split_planes, keep_face_ids, sizes=(36, 35), limit=600):
    """_tessellate_step in a process of its own. gmsh meshes several faces at once there, and a face it cannot mesh can then end the whole
    process (an access violation, which no try/except sees): that must not take a finished solve with it. After such an end once more with one thread."""
    h, out = tempfile.mkstemp(prefix="ratchet-surface-", suffix=".npz"); os.close(h)
    try:
        for threads in (contract.cores(), 1):
            r = subprocess.run([sys.executable, "-m", "viz", "--surface", json.dumps([os.path.abspath(step_path), list(split_planes), keep_face_ids, threads, sizes, out])],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=limit, cwd=os.path.dirname(os.path.abspath(__file__)))
            if r.returncode == 0:
                with np.load(out) as z: return (z["V"], z["tr"], z["fd"]) if len(z["tr"]) else None
            if r.returncode == 1: break  # an ordinary Python error: one thread would end the same way
        raise RuntimeError(f"no surface mesh of {os.path.basename(step_path)}: " + ((r.stderr or "").strip().splitlines() or [f"gmsh ended with code {r.returncode}"])[-1])
    finally:
        os.remove(out)


def _tessellate_step(step_path, split_planes=(), keep_face_ids=True, threads=None, sizes=(36, 35)):
    """sizes: (triangles around a full circle, the shortest number of them along the diagonal, the largest number of them there: 400). keep_face_ids: True: the ids the setup knows, None: gmsh's own numbers, False: none (-1)."""
    gmsh = load_step(step_path, split_planes, ids=keep_face_ids is not None)
    try:
        nt_ = threads or contract.cores()
        gmsh.option.setNumber("General.NumThreads", nt_)
        gmsh.option.setNumber("Mesh.MaxNumThreads2D", nt_)
        bb = gmsh.model.getBoundingBox(-1, -1)
        diag = max(math.dist(bb[:3], bb[3:]), 1e-6)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", sizes[0])
        gmsh.option.setNumber("Mesh.MeshSizeMax", diag / sizes[1])
        gmsh.option.setNumber("Mesh.MeshSizeMin", diag / (sizes[2] if len(sizes) > 2 else 400.0))  # without it some faces of real parts never finish or cannot be meshed at all
        gmsh.model.mesh.generate(2)
        P, tr, fd = extract_surface(gmsh); solid = solid_of_faces(gmsh)
        if len(tr): gmsh.model.mesh.setOrder(2); P, tr, fd = round_edges(gmsh, P, tr, fd)
    finally:
        gmsh.finalize()
    if not len(tr):
        return None
    used, inv = np.unique(tr, return_inverse=True)
    V = P[used]
    tr = inv.reshape(-1, 3)
    _, first, w_inv = np.unique(np.round(V / 1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    if len(first) < len(V):
        V = V[first]
        tr = w_inv.ravel()[tr]
    tr = orient_surface(V, tr, fd, solid)
    if keep_face_ids is False:
        fd = np.full(len(tr), -1, np.int64)
    return V, tr, fd


FINE_TRIS = 40000  # up to this many curved triangles each is drawn as four at least, so the values at its midside nodes show


@functools.lru_cache(None)
def cut_pattern(k):
    """A triangle x, y, z whose sides xy, yz, zx are halved k = (.., .., ..) times -> (triangles, corner shares of the inner points). The points are numbered: the corners, those along xy, yz and zx, the inner ones."""
    S = 1 << max(k); mid = lambda p, q: tuple((i + j) // 2 for i, j in zip(p, q)); todo = [((S, 0, 0), (0, S, 0), (0, 0, S), *k)]; tri = []
    while todo:  # a, b, c: how often the sides are still to be halved. A new side inside runs along an old one, or is the half of the most bent of them
        x, y, z, a, b, c = todo.pop(); n = (a > 0) + (b > 0) + (c > 0)
        if not n: tri.append((x, y, z)); continue
        while not (a and (n == 1 or b)): x, y, z, a, b, c = y, z, x, b, c, a  # turned so that the sides to halve come first
        u, v, w, h = mid(x, y), mid(y, z), mid(z, x), max(a, b) - 1
        if n == 1: todo += [(x, u, z, a - 1, h, 0), (u, y, z, a - 1, 0, h)]
        elif n == 2: todo += [(u, y, v, a - 1, b - 1, 0), (x, u, v, a - 1, 0, h), (x, v, z, h, b - 1, 0)]
        else: todo += [(x, u, w, a - 1, b - 1, c - 1), (u, y, v, a - 1, b - 1, c - 1), (w, v, z, a - 1, b - 1, c - 1), (u, v, w, c - 1, a - 1, b - 1)]
    row = {(S, 0, 0): 0, (0, S, 0): 1, (0, 0, S): 2}
    for e in range(3):
        for j in range(1, 1 << k[e]): p = [0, 0, 0]; p[(e + 1) % 3] = j * (S >> k[e]); p[e] = S - p[(e + 1) % 3]; row[tuple(p)] = len(row)
    edge = len(row); T = np.array([[row.setdefault(p, len(row)) for p in t] for t in tri]); return T, np.array(list(row)[edge:], float).reshape(-1, 3) / S


def smooth_surface(tri6, xyz, idx, bent=0.0109, most=5):
    """The curved triangles of the mesh (c0, c1, c2, m01, m12, m20) as flat ones, fine enough that a bent edge looks round: an edge is halved along its curve while its middle lies more than
    `bent` of its length off the straight line (0.0109: 72 pieces to a full circle). Each halving halves that share, so the count is known from the start, and the two triangles beside an edge use the same points: nothing comes apart.
    -> (points, triangles, the row of tri6 each is a piece of, three nodes and their shares per point). A value goes linearly between the nodes of an edge, so no colour passes the largest node value."""
    C, M = tri6[:, :3], tri6[:, 3:]; size = int(tri6.max(initial=0)) + 1; at = lambda ids: xyz[idx[ids]]; X6 = at(tri6)
    m = np.zeros(size, bool); m[C] = True; node = np.flatnonzero(m); r = np.zeros(size, np.int64); r[node] = np.arange(len(node)); n = len(node); V, MN, MW = [at(node)], [np.repeat(node[:, None], 3, 1)], [np.tile([1.0, 0.0, 0.0], (n, 1))]
    a = X6[:, :3]; e = a[:, [1, 2, 0]] - a; d = X6[:, 3:] - a - e / 2; x, y, z = (d[..., i] * e[..., j] - d[..., j] * e[..., i] for i, j in ((1, 2), (2, 0), (0, 1)))
    off = np.sqrt(x * x + y * y + z * z) / np.maximum((e * e).sum(2), 1e-300); need = np.ceil(np.log2(np.maximum(off, 1e-9) / bent)); need = np.where(off < 0.3, need, 0).clip(int(len(tri6) <= FINE_TRIS), most).astype(np.int64)
    times = np.zeros(size, np.int64)
    for k in range(1, most + 1): times[M[need == k]] = k  # one count per edge, the larger one should the rounding of its two triangles differ
    # the points along the edges, each counted from the corner with the lower number
    m = np.flatnonzero(times); w = np.zeros(size, np.int64); w[M.ravel()] = np.arange(M.size); t, i = np.divmod(w[m], 3); p, q = C[t, i], C[t, (i + 1) % 3]; p, q = np.minimum(p, q), np.maximum(p, q)
    c = (1 << times[m]) - 1; start = np.zeros(size, np.int64); start[m] = n + np.cumsum(c) - c; u = np.repeat(np.arange(len(m)), c); t = (np.arange(len(u)) + n - start[m][u] + 1) / (c[u] + 1); p, q, m = p[u], q[u], m[u]; n += len(u)
    V.append(at(p) * ((1 - t) * (1 - 2 * t))[:, None] + at(m) * (4 * t * (1 - t))[:, None] + at(q) * (t * (2 * t - 1))[:, None])
    MN.append(np.stack([np.where(t < 0.5, p, q), m, m], 1)); far = np.abs(1 - 2 * t); MW.append(np.stack([far, 1 - far, 0 * t], 1))
    # the pieces: all triangles with the same three counts are cut by one pattern
    k3 = times[M]; code = k3 @ [1, 8, 64]; o = np.argsort(code, kind="stable"); T, own = [np.zeros((0, 3), np.int64)], [np.zeros(0, np.int64)]
    for q in np.split(o, np.flatnonzero(np.diff(code[o])) + 1) if len(o) else []:
        k = k3[q[0]].tolist(); P, L = cut_pattern(tuple(k)); G = [r[C[q]]]
        for e in range(3):
            j = np.arange((1 << k[e]) - 1); s = start[M[q, e]][:, None]; G.append(np.where((C[q, e] < C[q, (e + 1) % 3])[:, None], s + j, s + j[::-1]))
        G.append(n + np.arange(len(q) * len(L)).reshape(len(q), -1)); T.append(np.concatenate(G, 1)[:, P].reshape(-1, 3)); own.append(np.repeat(q, len(P)))
        if not len(L): continue
        n += len(q) * len(L); V.append((np.concatenate([L * (2 * L - 1), 4 * L * L[:, [1, 2, 0]]], 1) @ X6[q]).reshape(-1, 3))
        big = L.argmax(1); inner = L.max(1) < 0.5; j = np.arange(len(L)); f, g = (big + 1) % 3, (big + 2) % 3  # which of the four pieces between corners and midsides the point is in
        MN.append(tri6[q][:, np.where(inner[:, None], [3, 4, 5], np.stack([big, 3 + big, 3 + g], 1))].reshape(-1, 3))
        MW.append(np.tile(np.where(inner[:, None], 1 - 2 * L[:, [2, 0, 1]], np.stack([2 * L[j, big] - 1, 2 * L[j, f], 2 * L[j, g]], 1)), (len(q), 1)))
    T, own = np.concatenate(T), np.concatenate(own); o = np.argsort(own, kind="stable"); return np.concatenate(V), T[o], own[o], np.concatenate(MN), np.concatenate(MW)


def build_wireframe(tri6, tri_body, xyz, idx):
    """Build curved FEA element wireframe (2 segments per quadratic edge via midside node) -> (mesh_used_ids, mesh_V, mesh_edges, mesh_edge_body)."""
    edges_a = np.concatenate([tri6[:, 0], tri6[:, 1], tri6[:, 2]])
    edges_b = np.concatenate([tri6[:, 1], tri6[:, 2], tri6[:, 0]])
    edges_m = np.concatenate([tri6[:, 3], tri6[:, 4], tri6[:, 5]])
    eb = np.concatenate([tri_body, tri_body, tri_body])
    lo = np.minimum(edges_a, edges_b)
    hi = np.maximum(edges_a, edges_b)
    # Deduplicate per body (bit-packed int64 when ids fit in 21 bits, ~4x faster than axis=0)
    if len(lo) and hi.max() < (1 << 21) and eb.max() < (1 << 20):
        _, first = np.unique((eb.astype(np.int64) << 42) | (lo.astype(np.int64) << 21) | hi.astype(np.int64), return_index=True)
    else:
        key = np.stack([eb, lo, hi], axis=1)
        _, first = np.unique(key, axis=0, return_index=True)
    ea, eb_, em, ebody = edges_a[first], edges_b[first], edges_m[first], eb[first]
    mesh_used = np.unique(np.concatenate([ea, eb_, em]))
    mvmap = np.full(len(idx), -1, np.int64)
    mvmap[mesh_used] = np.arange(len(mesh_used))
    ia, ib, im = mvmap[ea], mvmap[eb_], mvmap[em]
    segs = np.empty((len(first) * 2, 2), np.int64)
    segs[0::2, 0], segs[0::2, 1] = ia, im
    segs[1::2, 0], segs[1::2, 1] = im, ib
    seg_body = np.repeat(ebody, 2)
    return mesh_used, xyz[idx[mesh_used]], segs, seg_body


def shape(pd, tag, pre, made):
    """What a drawing takes from the mesh alone: its surface, the wire lines and where each drawn point lies between the nodes. The engine makes it while the solver works (pre["shape"]). made: json_bytes keeps the texts of its arrays there."""
    if "mesh" in pre:
        ids, xyz, tets10, body_ranges = pre["mesh"]
    else:
        ids, xyz, tets10, body_ranges = read_inp(f"{pd}/mesh/part-{tag}.inp")
    N = int(ids.max()) + 1
    if N < (1 << 21):
        def key(t):
            s = np.sort(t, axis=1).astype(np.int64)
            return (s[:, 0] << 42) | (s[:, 1] << 21) | s[:, 2]
    else:
        key = lambda t: np.sort(t, axis=1) @ np.array([N * N, N, 1], np.int64)
    # all tet faces with corners, edge midsides, opposite corner and owning element index
    shl = tets10.shape[1] == 6  # S6 shell: each element is one surface triangle (corners, then midsides), already wound as the engine wants
    if shl: F, M, opp, el_idx = tets10[:, :3], tets10[:, 3:], tets10[:, 0], np.arange(1, len(tets10) + 1, dtype=np.int64)
    elif "surf" in pre and "bf_ix" in pre: pass  # the engine names the outer faces: only those are built, below
    else:
        F = np.concatenate([tets10[:, list(c)] for c, _, _ in TET_FACES])
        M = np.concatenate([tets10[:, list(m)] for _, m, _ in TET_FACES])
        opp = np.concatenate([tets10[:, o] for _, _, o in TET_FACES])
        el_idx = np.tile(np.arange(1, len(tets10) + 1, dtype=np.int64), 4)
    sj = f"{pd}/mesh/surface-{tag}.json"
    known = "surf" in pre or os.path.exists(sj)
    if known:
        if "surf" in pre:
            T = np.asarray(pre["surf"], np.int64).reshape(-1, 4)
        else:
            T = np.array(json.load(open(sj, encoding="utf-8"))["tris"], np.int64).reshape(-1, 4)
        tri_c, fid_fea = T[:, :3], T[:, 3]
        if "bf_ix" in pre and not shl:
            # match only against the boundary faces (~4-8% of all tet faces) instead of sorting all 4*E faces
            side, el = np.divmod(np.asarray(pre["bf_ix"], np.int64), len(tets10)); nodes = np.array([[*c, *m, o] for c, m, o in TET_FACES])[side]; B7 = tets10[el[:, None], nodes]
            Fb, Mb, ob, eb_ = B7[:, :3], B7[:, 3:6], B7[:, 6], el + 1
            kb = key(Fb)
            order = np.argsort(kb)
            pos = order[np.searchsorted(kb[order], key(tri_c))]
            Fc, Fm, o, tri_el = Fb[pos], Mb[pos], ob[pos], eb_[pos]
        else:
            k = key(F)
            order = np.argsort(k)
            pos = order[np.searchsorted(k[order], key(tri_c))]
            Fc, Fm = F[pos], M[pos]
            o, tri_el = opp[pos], el_idx[pos]
        # Map each directed edge (tri_c[:,i], tri_c[:,j]) to the matching midside from Fm
        tri_m = np.empty_like(tri_c)
        for ei, (ci, cj) in enumerate(((0, 1), (1, 2), (2, 0))):
            p0, p1 = tri_c[:, ci], tri_c[:, cj]
            m0 = ((Fc[:, 0] == p0) & (Fc[:, 1] == p1)) | ((Fc[:, 1] == p0) & (Fc[:, 0] == p1))
            m1 = ((Fc[:, 1] == p0) & (Fc[:, 2] == p1)) | ((Fc[:, 2] == p0) & (Fc[:, 1] == p1))
            tri_m[:, ei] = np.where(m0, Fm[:, 0], np.where(m1, Fm[:, 1], Fm[:, 2]))
    else:
        k = key(F)
        _, first, cnt = np.unique(k, return_index=True, return_counts=True)
        sel = first[cnt == 1]
        tri_c, tri_m, o, fid_fea, tri_el = F[sel], M[sel], opp[sel], np.full(len(sel), -1, np.int64), el_idx[sel]
    idx = np.full(N, -1, np.int64)
    idx[ids] = np.arange(len(ids))
    a, b, c, d = (xyz[idx[x]] for x in (tri_c[:, 0], tri_c[:, 1], tri_c[:, 2], o))
    flip = np.zeros(len(a), bool) if shl else np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) > 0
    tri_c = np.where(flip[:, None], tri_c[:, [0, 2, 1]], tri_c)
    tri_m = np.where(flip[:, None], tri_m[:, [2, 1, 0]], tri_m)
    tri6_fea = np.concatenate([tri_c, tri_m], axis=1)  # (F, 6): c0, c1, c2, m01, m12, m20
    tb_fea = np.zeros(len(tri6_fea), np.int64)
    if len(body_ranges) > 1:
        for bi, (_, e0, e1) in enumerate(body_ranges):
            tb_fea[(tri_el >= e0) & (tri_el <= e1)] = bi

    # Build FEA mesh wireframe (always from the actual FEA elements, curved through midsides)
    mesh_used, mesh_V, mesh_edges, mesh_edge_body = build_wireframe(tri6_fea, tb_fea, xyz, idx)

    if known:  # what is drawn is the surface the solver worked on, its curved faces cut fine enough to look round, with the number of the CAD face each triangle lies on
        V, tri, own, map_nodes, map_weights = smooth_surface(tri6_fea, xyz, idx); fid, tb = fid_fea[own], tb_fea[own]
    else:
        used = np.unique(tri_c)
        vmap = np.full(N, -1, np.int64)
        vmap[used] = np.arange(len(used))
        tri = vmap[tri_c]
        V = xyz[idx[used]]
        fid = fid_fea
        tb = tb_fea
        map_nodes = np.stack([used, used, used], axis=1)
        map_weights = np.tile(np.array([[1.0, 0.0, 0.0]]), (len(used), 1))

    body_extra = {}
    if len(body_ranges) > 1:
        body_extra = {
            "bodies": [nm for nm, _, _ in body_ranges],
            "tri_body": tb,
            "mesh_edge_body": mesh_edge_body,
        }
    drawn = {"vertices": np.round(V, 4).ravel(), "triangles": tri.ravel(), "face_ids": fid, "mesh_vertices": np.round(mesh_V, 4).ravel(), "mesh_edges": mesh_edges.ravel(), **body_extra}
    json_bytes(drawn, made); return ids, xyz, tets10, body_ranges, N, idx, shl, mesh_used, map_nodes, map_weights, drawn


def main(pd, tag="fine", step=None, preloaded=None):
    pre = preloaded or {}; made = {}  # the files of the steps share the mesh
    ids, xyz, tets10, body_ranges, N, idx, shl, mesh_used, map_nodes, map_weights, drawn = ("shape" in pre and pre["shape"](made)) or shape(pd, tag, pre, made)
    su = pre["setup"] if "setup" in pre else (json.load(open(f"{pd}/setup.json", encoding="utf-8")) if os.path.exists(f"{pd}/setup.json") else {})
    fields, extra = {}, {}
    an = su.get("analysis", "static")
    import combine
    names = combine.names(su)  # bolts add a first step `preload`; the combinations of load cases come last
    heat = an in thermal.ANALYSES; timed = heat or an == "transient"
    import vibration  # not at the top: it reads mises from here
    shapes = an in ("buckle", *vibration.MODAL)  # results that are, or are made from, mode shapes
    if timed: names = thermal.frame_names(su); names = names if len(names) > 1 else []  # over time each result time is a step
    fea = f"{pd}/fea/{tag}"
    ex = f"{pd}/fea/{tag}/excluded.json"
    ex_ids = pre["excluded"] if "excluded" in pre else (json.load(open(ex, encoding="utf-8")) if os.path.exists(ex) else [])
    ex_arr = np.asarray(ex_ids, np.int64) if len(ex_ids) else np.empty(0, np.int64)
    gl = lambda a: np.asarray(a, float).ravel()
    # extremes count only solid-element nodes: bolt, pin and remote-load reference nodes sit in *NODE too ("max at node 15136" of a 15131-node mesh)
    solid = np.zeros(N, bool); solid[tets10] = True
    # a mode may live in a mating body, so only Support Zones / singularities stay excluded for modes
    mate_n = np.zeros(N, bool)
    for nm_, e0, e1 in body_ranges if len(body_ranges) > 1 else ():
        if nm_ != "PART": mate_n[tets10[e0 - 1:e1]] = True
    mate_ex = ex_arr[(ex_arr >= 0) & (ex_arr < N)]; mate_ex = mate_ex[mate_n[mate_ex]]  # the excluded set's mating-body nodes: deflection leaves these out, criteria.exclude nodes stay in
    def _mask_of(arr):
        m = np.zeros(N, bool)
        if len(arr):
            v = arr[(arr >= 0) & (arr < N)]
            m[v] = True
        return m
    ex_mask, mate_ex_mask, empty_mask = _mask_of(ex_arr), _mask_of(mate_ex), np.zeros(N, bool)
    def blend(arr):
        w = map_weights[..., None] if arr.ndim > 1 else map_weights
        return arr[map_nodes[:, 0]] * w[:, 0] + arr[map_nodes[:, 1]] * w[:, 1] + arr[map_nodes[:, 2]] * w[:, 2]
    extra_files = []
    # an assembly: each body has its own yield, its own excluded nodes and its own extremes (`parts`)
    body_m, body_n, body_own, xp = {}, {}, {}, f"{pd}/fea/{tag}/excluded-parts.json"
    if len(body_ranges) > 1 and an in ("static", "thermal_stress"):
        import materials
        for m_ in [{"name": "PART", "material": su.get("material")}, *su.get("mating_parts", [])]:
            try: body_m[m_["name"]] = materials.fill(m_.get("material") or {})
            except ValueError: body_m[m_["name"]] = {}
        if heat: thermal.fill({"material": body_m["PART"], "mating_parts": [{"material": v_} for k_, v_ in body_m.items() if k_ != "PART"]})
        exp_ = json.load(open(xp, encoding="utf-8")) if os.path.exists(xp) else {}
        for nm_, e0, e1 in body_ranges:
            body_own[nm_] = own_ = _mask_of(tets10[e0 - 1:e1].ravel()); body_m.setdefault(nm_, {})
            body_n[nm_] = (~own_ | (ex_mask if nm_ == "PART" else _mask_of(np.asarray(exp_.get(nm_, []), np.int64))), ~own_)
    def part_ext(D_blk, S_blk, label, T_blk=None, P_blk=None):  # {"parts": {body: {"yield_MPa", field: extremes}}} of the shown step, {} for a single body
        return {"parts": {nm_: {"yield_MPa": strength.of(su, body_m[nm_]), **field_extremes(D_blk, S_blk, label, *sk_, T_blk=T_blk, P_blk=P_blk, m_=body_m[nm_], own=~sk_[1])} for nm_, sk_ in body_n.items()}} if body_n else {}
    def ext(nids, vals, step_label, skip=None, raw=None):
        """Single source of result extremes: {"max": {...}, "min": {...}} over every node (corner and midside) not in the mask `skip`
        (default: the excluded set) and present in the mesh; pics.py prints exactly these numbers."""
        nids = np.asarray(nids, np.int64); vals = np.asarray(vals, float)
        sk_m = ex_mask if skip is None else skip
        ok = (nids >= 0) & (nids < N)
        ok[ok] = (idx[nids[ok]] >= 0) & solid[nids[ok]]
        live = ok.copy()
        live[ok] &= ~sk_m[nids[ok]]
        if not live.any(): live = ok  # everything excluded: fall back to all nodes
        if not live.any(): return None
        ii = np.nonzero(live)[0]
        o = {}
        for nm_, j in (("max", ii[np.argmax(vals[ii])]), ("min", ii[np.argmin(vals[ii])])):
            o[nm_] = {"value": float(f"{vals[j]:.9g}"), "node": int(nids[j]), "xyz": [float(f"{c:.6g}") for c in xyz[idx[nids[j]]]], "step": step_label}
        if raw is not None and o["min"]["value"] >= 10.0:  # every live node at the display cap of 10: the real minimum (value, node, place) rides along, so the picture names it
            rw = np.asarray(raw, float); j = ii[np.argmin(rw[ii])]
            o["min_uncapped"] = {"value": float(f"{rw[j]:.9g}"), "node": int(nids[j]), "xyz": [float(f"{c:.6g}") for c in xyz[idx[nids[j]]]], "step": step_label}
        return o
    if "frd" in pre or solvers.solved(fea):
        import strength
        if "frd" in pre:
            B, fac_100cl = pre["frd"], pre.get("frd_100cl")
        else:
            u_ = np.unique(tets10) if shl else None; B = solvers.result_blocks(fea, (u_, xyz[idx[u_]], None if shapes else strength.side(su, xyz[idx[u_]], np.searchsorted(u_, tets10))) if shl else None, values=shapes, setup=su); B, fac_100cl = B if shapes else (B, None)
        frag_ = lambda m_: strength.ruled(m_) and bool(strength.of(su, m_))
        part_m = su.get("material") or {}
        _scache = {}  # id(S_blk) -> (vm_all, s1_all), (id(S_blk), the material) -> what the rule of a brittle or a fibre material holds against its strength: computed once per step, shared by step_vm_max, field_extremes and pack_fields
        def _stress_inv(S_blk):
            key_ = id(S_blk)
            if key_ not in _scache:
                sa_ = S_blk[:, 1:7]
                _scache[key_] = (mises(sa_), principal_stresses(sa_)[:, 2])
            return _scache[key_]
        def judged(S_blk, m_):  # the stress per node that is held against strength.of(su, m_)
            if not frag_(m_): return _stress_inv(S_blk)[0]
            ck_ = repr([m_.get(k_) for k_ in ("Sut_MPa", "Suc_MPa", "strength_MPa", "direction")]); key_ = (id(S_blk), ck_)
            if ck_ not in _scache: _scache[ck_] = strength.axes(m_, xyz, idx[tets10] if shl else None)
            if key_ not in _scache: _scache[key_] = strength.equivalent(S_blk[:, 1:7], m_, _scache[ck_] and _scache[ck_][idx[S_blk[:, 0].astype(np.int64)]])
            return _scache[key_]
        def interp_at(arr, cols):
            r = np.full(N, -1, np.int64)
            r[arr[:, 0].astype(np.int64)] = np.arange(len(arr))
            vals = arr[:, 1:1 + cols]
            return vals[r[map_nodes[:, 0]]] * map_weights[:, 0:1] + vals[r[map_nodes[:, 1]]] * map_weights[:, 1:2] + vals[r[map_nodes[:, 2]]] * map_weights[:, 2:3]
        def at_nodes(arr, nids, cols):
            r = np.full(N, -1, np.int64)
            r[arr[:, 0].astype(np.int64)] = np.arange(len(arr))
            return arr[r[nids], 1:1 + cols]
        def step_vm_max(S_blk):  # governing-step choice: max von Mises over non-excluded nodes
            if S_blk is None or not len(S_blk): return 0.0
            e_ = ext(S_blk[:, 0], judged(S_blk, part_m), None)
            return e_["max"]["value"] if e_ else 0.0
        def yield_at(S_blk, T_blk, m_=part_m):  # the yield strength at the stress nodes: one number, or by temperature
            y = strength.of(su, m_)
            if strength.ruled(m_): return y
            return thermal.at_temperature(m_, "yield_MPa", at_nodes(T_blk, S_blk[:, 0].astype(np.int64), 1)[:, 0]) if T_blk is not None and "yield_MPa" in (m_.get("by_temperature") or [{}])[0] else y
        def field_extremes(D_blk, S_blk, step_label, skip=None, skip_u=mate_ex_mask, T_blk=None, P_blk=None, m_=part_m, own=None):  # criteria.exclude is a stress/SF rule: deflection skips only skip_u. own: the nodes of one body of an assembly, the only ones that are looked at then
            out_ = {}
            def of(blk): return slice(None) if own is None else np.flatnonzero(own.take(blk[:, 0].astype(np.int64), mode="clip"))
            if D_blk is not None:
                w_ = of(D_blk); e_ = ext(D_blk[w_, 0], np.linalg.norm(D_blk[w_, 1:4], axis=1), step_label, skip_u)
                if e_: out_["umag"] = e_
            if S_blk is not None:
                w_ = of(S_blk); n_ = S_blk[w_, 0]; vm_, s1_ = (v_[w_] for v_ in _stress_inv(S_blk)[:2])
                e_ = ext(n_, vm_, step_label, skip)
                if e_: out_["mises"] = e_
                e_ = ext(n_, s1_, step_label, skip)  # max principal leaves the excluded regions out too, as von Mises and SF do
                if e_: out_["s1"] = e_
                y = yield_at(S_blk, T_blk, m_)
                if y is not None:
                    sf_ = (y[w_] if isinstance(y, np.ndarray) else y) / np.maximum(judged(S_blk, m_)[w_], 1e-9)
                    e_ = ext(n_, np.minimum(sf_, 10.0), step_label, skip, raw=sf_)
                    if e_: out_["sf"] = e_
            if T_blk is not None:
                w_ = of(T_blk); e_ = ext(T_blk[w_, 0], T_blk[w_, 1], step_label, skip_u)
                if e_: out_["T"] = e_
            if P_blk is not None:
                w_ = of(P_blk); e_ = ext(P_blk[w_, 0], np.maximum(P_blk[w_, 1], 0.0), step_label, skip)
                if e_: out_["peeq"] = e_
            return out_
        def pack_fields(D_blk, S_blk, norm=None, T_blk=None, P_blk=None):  # norm: the scale to divide displacements by (a mode's picture scale), None = as is
            fl, w_extra = {}, {}
            if D_blk is not None:
                u3 = interp_at(D_blk, 3)
                mu3 = at_nodes(D_blk, mesh_used, 3)
                if norm is not None:
                    u3 = u3 / norm
                    mu3 = mu3 / norm
                fl.update(ux=u3[:, 0], uy=u3[:, 1], uz=u3[:, 2], umag=np.linalg.norm(u3, axis=1))
                w_extra["mesh_disp"] = gl(mu3)
            if S_blk is not None:
                vm_all, s1_all = _stress_inv(S_blk)[:2]
                vs = interp_at(np.column_stack([S_blk[:, 0], vm_all, s1_all]), 2)
                fl["mises"], fl["s1"] = vs[:, 0], vs[:, 1]
                if pre.get("inside"): fl["six"] = interp_at(S_blk, 6)
                y, q = yield_at(S_blk, T_blk), judged(S_blk, part_m)
                if any(strength.of(su, m_) for m_ in body_m.values()):  # each body against its own strength; without one it is drawn at the cap
                    y, q = np.full(len(S_blk), 1e30), vm_all
                    for nm_, own_ in body_own.items():
                        if not strength.of(su, body_m[nm_]): continue
                        on_ = np.flatnonzero(own_[S_blk[:, 0].astype(np.int64)]); y_, q_ = yield_at(S_blk, T_blk, body_m[nm_]), judged(S_blk, body_m[nm_]); y[on_] = y_[on_] if isinstance(y_, np.ndarray) else y_
                        if q_ is not vm_all: q = q.copy() if q is vm_all else q; q[on_] = q_[on_]
                if isinstance(y, np.ndarray): y = interp_at(np.column_stack([S_blk[:, 0], y]), 1)[:, 0]
                if y is not None: fl["sf"] = np.minimum(y / np.maximum(fl["mises"] if q is vm_all else interp_at(np.column_stack([S_blk[:, 0], q]), 1)[:, 0], 1e-9), 10.0)
            if T_blk is not None: fl["T"] = interp_at(T_blk, 1)[:, 0]
            if P_blk is not None: fl["peeq"] = np.maximum(interp_at(P_blk, 1)[:, 0], 0.0)
            return {k_: gl(v_) for k_, v_ in fl.items()}, w_extra
        B = {k: [b[b[:, 0] < N] if len(b) and b[:, 0].max() >= N else b for b in v] for k, v in B.items()}  # nodes the solver deck adds for itself (nonlinear.energy_scale) are not in the mesh file
        if thermal.times(su): import nonlinear; B = nonlinear.shown_blocks(fea, B, len(thermal.frame_names(su)))  # not at the top: nonlinear.py reads from here
        D, S, T, PE = B.get("DISP", []), B.get("STRESS", []), B.get("NDTEMP", []) if heat else [], B.get("PE", [])
        if heat and len(T) == len(thermal.frame_names(su)) + 1: D, S, T, PE = D[1:], S[1:], T[1:], PE[1:]  # read from disk: the step that only sets the start temperature (thermal.job)
        if timed and names:  # the result time with the largest stress (or temperature) is the picture; the view gets at most thermal.SHOWN of them, evenly thinned
            top = int(np.argmax([step_vm_max(x) for x in S] if S else [ext(x[:, 0], x[:, 1], None, mate_ex_mask)["max"]["value"] for x in T]))
            keep = sorted({top if step is None else names.index(step) if step in names else top, *(round(i * (len(names) - 1) / (thermal.SHOWN - 1)) for i in range(thermal.SHOWN))})
            D, S, T, PE = [[b[k] for k in keep] if b else [] for b in (D, S, T, PE)]; names = [names[k] for k in keep]
            if step not in names: step_sel = names.index(thermal.frame_names(su)[top])
        get = lambda b, k: b[k] if k < len(b) else None
        if shapes:  # mode shapes normalised to max |u| = 1; buckle's first block is the static preload (factor 0), never a mode
            fac = fac_100cl if fac_100cl is not None else solvers.result_blocks(fea, values=True)[1]  # one per DISP block: frequency (Hz) or buckling factor
            nm_ = su.get("buckle" if an == "buckle" else "modes")
            if an != "buckle" and isinstance(nm_, int) and (len(fac) != len(D) or len(D) > nm_ > 0): D = D[-nm_:]; fac = (solvers.eigenvalues(fea, an) + [None] * len(D))[:len(D)]  # static preload steps come first
            fac = fac if len(fac) == len(D) else [None] * len(D)
            if an == "buckle" and D and None not in fac and nm_: pairs = solvers.buckle_modes(fea, su, D, fac)  # a negative factor is a real mode (the reversed load), so Mode k is bfk of the probe table
            else: pairs = list(zip(D, fac)) if an != "buckle" else list(zip(D, fac))[1 if len(D) > 1 else 0:]
            pairs = [(d_, f_, k + 1) for k, (d_, f_) in enumerate(pairs)]  # (shape, factor, mode number) before any zero shape is dropped
            pairs = [p_ for p_ in pairs if np.abs(p_[0][:, 1:4]).max() > 0]
            if isinstance(nm_, int) and nm_ > 0: pairs = pairs[:nm_]
            modes = [d_ for d_, _, _ in pairs]
            lab = lambda mi: f"Mode {pairs[mi][2]}" + (f" ({'bf' if an == 'buckle' else 'f'} {pairs[mi][1]:.{4 if an == 'buckle' else 5}g}{'' if an == 'buckle' else ' Hz'})" if pairs[mi][1] is not None else "")  # Hz at 5 significant figures, as the engine log and report
            def mode_sc(d_):  # the picture's scale: the largest |u| over every node, so the legend peak is 1
                return max(np.linalg.norm(d_[:, 1:4], axis=1).max(), 1e-30)
            def mode_ext(d_, mi):
                sc_ = mode_sc(d_)
                return field_extremes(d_[:, :4] / np.array([1.0, sc_, sc_, sc_]), None, lab(mi), skip_u=empty_mask)  # a mode may live in a mating body: nothing is left out
            def mode_spr(d_):  # the engine's mode_local count (engine.mode_spread: every node over 10% of the peak), so the picture title and the engine log name one number
                u_ = np.linalg.norm(d_[:, 1:4], axis=1)
                return {"n": int((u_ > 0.1 * u_.max()).sum()) if u_.size and u_.max() > 0 else 0, "of": int(u_.size)}
            if an in vibration.KINDS:  # the response (vibration.views): one shown step per frequency, or the RMS or combined peak; the mode shapes follow
                vw_ = vibration.read_views(fea); steps_ = [{"id": f"{tag}--{re.sub(r'[^A-Za-z0-9_.-]+', '_', v_['label'])}" if q else tag, "label": v_["label"]} for q, v_ in enumerate(vw_)] + [{"id": f"{tag}--mode-{pairs[mi][2]}", "label": lab(mi)} for mi in range(len(modes))]
                def full(ids_, a_): z_ = np.zeros((N, *a_.shape[1:])); z_[ids_] = a_; return z_
                def view(v_):
                    u_ = full(v_["ids"], v_["u"]); f_ = {k_: x_ for k_, x_ in v_.items() if k_ not in ("ids", "u", "label")}; raw_ = f_.get("sf")
                    if raw_ is not None: f_["sf"] = np.minimum(raw_, 10.0)
                    u3 = blend(u_); fl = {"ux": u3[:, 0], "uy": u3[:, 1], "uz": u3[:, 2], **{k_: blend(full(v_["ids"], x_)) for k_, x_ in f_.items()}}
                    return {k_: gl(x_) for k_, x_ in fl.items()}, {"step": v_["label"], "steps": steps_, "mesh_disp": gl(u_[mesh_used]), "extremes": {k_: e_ for k_, x_ in f_.items() if (e_ := ext(v_["ids"], x_, v_["label"], mate_ex_mask if k_ in ("umag", "amag") else None, raw=raw_ if k_ == "sf" else None))}}
                fields, wex = view(vw_[0]); extra.update(wex)
                if step is None:
                    extra_files += [(steps_[q]["id"], *view(v_)) for q, v_ in enumerate(vw_) if q]
                    for mi, d_ in enumerate(modes): mf, mwex = pack_fields(d_, None, norm=mode_sc(d_)); extra_files.append((f"{tag}--mode-{pairs[mi][2]}", mf, {"mode": pairs[mi][2], "steps": steps_, "extremes": mode_ext(d_, mi), "spread": mode_spr(d_), **mwex}))
            elif modes:
                fields, wex = pack_fields(modes[0], None, norm=mode_sc(modes[0]))
                extra.update(mode=pairs[0][2], extremes=mode_ext(modes[0], 0), spread=mode_spr(modes[0]), **wex)
                if len(modes) == 1: extra["step"] = lab(0)  # no list of steps says its frequency or factor
                if len(modes) > 1 and step is None:
                    extra["steps"] = [{"id": tag if mi == 0 else f"{tag}--mode-{mi + 1}", "label": lab(mi)} for mi in range(len(modes))]
                    for mi in range(1, len(modes)):
                        mf, mwex = pack_fields(modes[mi], None, norm=mode_sc(modes[mi]))
                        extra_files.append((f"{tag}--mode-{mi + 1}", mf, {"mode": pairs[mi][2], "steps": extra["steps"], "extremes": mode_ext(modes[mi], mi), "spread": mode_spr(modes[mi]), **mwex}))
        elif names:  # multi-step: requested step, else the one with the largest max von Mises on non-excluded nodes
            k_sel = names.index(step) if step in names else step_sel if timed else contract.first_top([step_vm_max(x) for x in S[:len(names)]]) if S else 0
            fields, wex = pack_fields(get(D, k_sel), get(S, k_sel), T_blk=get(T, k_sel), P_blk=get(PE, k_sel))
            extra.update(step=names[k_sel], extremes=field_extremes(get(D, k_sel), get(S, k_sel), names[k_sel], T_blk=get(T, k_sel), P_blk=get(PE, k_sel)), **part_ext(get(D, k_sel), get(S, k_sel), names[k_sel], get(T, k_sel), get(PE, k_sel)), **wex)
            if len(names) > 1 and step is None:
                step_list = extra["steps"] = [{"id": tag if si == k_sel else f"{tag}--{re.sub(r'[^A-Za-z0-9_.-]+', '_', sn)}", "label": sn} for si, sn in enumerate(names)]
                for si, sn in enumerate(names):
                    if si == k_sel: continue
                    sf_, swex = pack_fields(get(D, si), get(S, si), T_blk=get(T, si), P_blk=get(PE, si))
                    extra_files.append((step_list[si]["id"], sf_, {"step": sn, "steps": step_list, "extremes": field_extremes(get(D, si), get(S, si), sn, T_blk=get(T, si), P_blk=get(PE, si)), **part_ext(get(D, si), get(S, si), sn, get(T, si), get(PE, si)), **swex}))
            if len(names) > 1 and len(S) == len(names) and not timed:  # over all cases: the largest von Mises stress at every point and the case it comes from; every step's file carries it
                VM = np.array([_stress_inv(s_)[0] for s_ in S]); w_ = (VM >= (1 - contract.TIE) * VM.max(0)).argmax(0); at_ = lambda n_: names[w_[np.flatnonzero(S[0][:, 0] == n_)[0]]]
                pv_ = np.array([interp_at(np.column_stack([S[0][:, 0], v_]), 1)[:, 0] for v_ in VM]); we_ = ext(S[0][:, 0], VM.max(0), None)
                for x_ in (we_ or {}).values(): x_["step"] = at_(x_["node"])
                for ef, eex in [(fields, extra), *((f_, x_) for _, f_, x_ in extra_files)]:
                    ef.update(mises_worst=gl(pv_.max(0)), worst_case=(pv_ >= (1 - contract.TIE) * pv_.max(0)).argmax(0)); eex["cases"] = names
                    if we_: eex.setdefault("extremes", {})["mises_worst"] = we_
        else:
            fields, wex = pack_fields(get(D, 0), get(S, 0), T_blk=get(T, 0), P_blk=get(PE, 0))
            extra.update(extremes=field_extremes(get(D, 0), get(S, 0), None, T_blk=get(T, 0), P_blk=get(PE, 0)), **part_ext(get(D, 0), get(S, 0), None, get(T, 0), get(PE, 0)), **wex)
    def _load_node_sf(pre_key, jpath):
        if pre_key in pre:
            fk, raw_v = np.asarray(pre[pre_key][0], np.int64), np.asarray(pre[pre_key][1], float)
            cap_v = np.minimum(raw_v, 10.0)
        elif os.path.exists(jpath):
            d_ = json.load(open(jpath, encoding="utf-8"))
            fk = np.fromiter(map(int, d_.keys()), np.int64, len(d_))
            raw_v = np.fromiter(map(float, d_.values()), float, len(d_))
            cap_v = np.minimum(raw_v, 10.0)
        else:
            return None, None
        arr_ = np.full(N, 10.0, float)
        ok_ = (fk >= 0) & (fk < N)
        arr_[fk[ok_]] = cap_v[ok_]
        return gl(blend(arr_)), (ext(fk, cap_v, None, raw=raw_v) if len(fk) else None)
    for key in ("fatigue", "fdm"):  # capped at 10; a whole-history result, so every step's file carries it. fdm: the layer (build-direction) SF from fdm.run
        sf_n, sf_e = _load_node_sf(key, f"{pd}/fea/{tag}/{key}.json")
        if sf_n is None: continue
        fields[f"{key}_n"] = sf_n
        if sf_e:
            extra.setdefault("extremes", {})[f"{key}_n"] = sf_e
            for _, ef, eex in extra_files:
                ef[f"{key}_n"] = sf_n
                eex.setdefault("extremes", {})[f"{key}_n"] = sf_e
    excl = np.nonzero(blend(ex_mask.astype(float)) >= 0.5)[0].tolist()
    excl_u = np.nonzero(blend(mate_ex_mask.astype(float)) >= 0.5)[0].tolist()  # deflection greys only the mating-body nodes it skipped (pics.py greys stress/SF with "excluded")
    base_out = {"tag": tag, "units": "mm, MPa", **{k: drawn[k] for k in ("vertices", "triangles", "face_ids")}, "excluded": excl, "excluded_umag": excl_u, **drawn}
    def ranges_for(fl, ex):
        # vertex values are blends of FEA nodes, so their min/max stop short of the node peaks job_results reports;
        # stress and SF legends take the node extremes (the same numbers pics.py prints)
        r_ = {k_: [v_.min().item(), v_.max().item()] for k_, v_ in fl.items()}
        for k_ in ("mises", "mises_worst", "s1", "sf", "amag", "fatigue_n", "fdm_n", "peeq"):  # fatigue too: its legend min is results.json fatigue n_min (excluded nodes left out), not a surface blend
            if k_ in r_ and ex and k_ in ex: r_[k_] = [ex[k_]["min"]["value"], ex[k_]["max"]["value"]]
        for k_ in ("umag", "T"):
            if k_ in r_ and ex and k_ in ex: r_[k_] = [ex[k_]["min"]["value"], ex[k_]["max"]["value"]]  # the Part's node extremes, as the picture and the umax probe; a mode too (legend peak 1)
        return r_
    out = {**base_out, "fields": fields, "ranges": ranges_for(fields, extra.get("extremes")), **extra}
    if pre.get("inside"): return [out, *({**base_out, "tag": sid, "fields": ef, "ranges": {}, **eex} for sid, ef, eex in extra_files)]  # the values at every node, for a cut (cut.py): nothing is written
    os.makedirs(f"{pd}/viz", exist_ok=True)
    p = f"{pd}/viz/{tag}.json"
    with open(p, "wb") as h: h.write(json_bytes(out, made))
    all_ = [out]
    for sid, ef, eex in extra_files:
        eo = {**base_out, "tag": sid, "fields": ef, "ranges": ranges_for(ef, eex.get("extremes")), **eex}; all_.append(eo)
        with open(f"{pd}/viz/{sid}.json", "wb") as h: h.write(json_bytes(eo, made))
    if fields and step is None:  # the same results in one small binary file for the page (viz/<tag>.rlv)
        import views
        views.save(pd, tag, all_, views.on_vertices(pre.get("contact"), blend, N))
    print(f"viz {tag}: {len(map_nodes)} vertices, {len(drawn['face_ids'])} triangles, {len(drawn['mesh_edges']) // 2} wire segs, {os.path.getsize(p)} bytes")
    return picwait.names(all_)  # the pictures it will get


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--surface"]:  # _tessellate_apart
        *a, out = json.loads(a[1]); V, tr, fd = _tessellate_step(*a) or (np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int64))
        np.savez(out, V=V, tr=tr, fd=fd); sys.exit(0)
    st = a.pop(a.index("--step") + 1) if "--step" in a else None
    if "--step" in a: a.remove("--step")
    main(a[0], *(a[1:2]), step=st)
